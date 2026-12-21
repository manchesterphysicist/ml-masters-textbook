# Chapter 18 — Sequence Models, Transformers, Statistical NLP & Information Retrieval

> **Module:** `M18` (Part IV — Deep Learning, CV & NLP) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 4.5 h | **Lab Time:** 4.0 h | **Companion Labs:** `L24` (*IR Search Engine [BM25 + Dirichlet QL] & MLMI13 Sentiment Practical*) & `L25` (*Stacked Transformer, Causal GPT & Postcode OCR VLM*)

### Prerequisites
- **Chapter 03 (`M03`):** maximum likelihood estimation (MLE), binomial hypothesis testing, cross-validation variance, and statistical significance thresholds.
- **Chapter 04 (`M04`):** Shannon entropy $H(X)$ (**nats** with $\ln$, $H_2(X)$ **bits** with $\log_2$), cross-entropy, KL divergence, and log-sum-exp numerical stability.
- **Chapter 10 (`M10`):** discrete Markov chains, Hidden Markov Models (HMMs), Forward–Backward posteriors, and Viterbi dynamic programming.
- **Chapter 14 (`M14`):** feedforward MLPs, reverse-mode automatic differentiation (VJPs), gradient descent/Adam, dropout, residual connections, and variance-preserving initialization.
- Everything additional — Backpropagation Through Time (BPTT) spectral dynamics, scaled dot-product attention variance scaling, Dirichlet–Multinomial smoothing for Query Likelihood language models, Zipf's Law, the exact two-tailed Sign Test with tie-splitting, GRU/LSTM/Highway gating, Transformer Multi-Head Self-Attention and Layer Normalization, autoregressive decoding (temperature, Top-$K$, Top-$P$, Beam Search), IBM word alignment EM, MT evaluation (BLEU, METEOR, TER, HyTER), and low-resource MT hallucination evaluation (`QuantHaLL`) — is derived self-contained in **§18.0–§18.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Analyze vanishing and exploding gradients in recurrent networks via BPTT Jacobian products, prove why scaling dot-product attention logits by $1/\sqrt{d_k}$ preserves unit variance, and connect Dirichlet–Multinomial conjugacy to classical IR language-model smoothing.
2. Build and evaluate a classical Information Retrieval pipeline: regex tokenization preserving words, Zipf's Law fitting, $O(1)$ positional inverted indexing, TF-IDF cosine Vector Space Model, Okapi BM25 (without repeated-term double-counting), and OOV-safe Laplace, Lidstone, and Dirichlet Query Likelihood models.
3. Implement and rigorously compare sentiment classifiers — lexicon-based scoring, unsmoothed vs. Laplace-smoothed Multinomial Naive Bayes, Porter stemming, $n$-grams, POS open-class filtering, SVMs, and Doc2Vec embeddings — using 10-fold cross-validation and the exact two-tailed binomial Sign Test.
4. Derive Elman/Jordan/Bi-RNNs, GRU, LSTM (with constant error carousel and diagonal peepholes), Highway Networks, Bahdanau/Luong attention, the full stacked Encoder–Decoder **Transformer** (1D/2D Fourier positional encodings, MHSA, causal masking, cross-attention, exact LayerNorm, GELU), teacher-forcing NLL, and autoregressive decoding (Temperature, Top-$K$, Top-$P$, Beam Search), including visual sequence modeling (quantized EMNIST GPT and Postcode OCR VLM).
5. Formulate the noisy-channel SMT objective, derive exact E/M updates for IBM Models 1 & 2 and Forward–Backward EM for HMM word alignment, contrast IBM Model 4 fertility/distortion and self-normalized NMT softmax, and compute clipped BLEU, WER, TER, METEOR, HyTER, and `QuantHaLL` evaluation metrics.
6. Complete **Companion Labs `L24` and `L25`**, resolving every upstream bug, math erratum, and API hygiene issue flagged in `02_NOTATION_AND_ANNOTATIONS.md`.

---

## `18.0` Prerequisite Bridge: BPTT, Scaled Dot-Product Attention & Dirichlet–Multinomial Smoothing

### Unified Notation Bridge

`M18` unifies Cambridge `MLMI/4F10`, `MLMI/MLMI8`, `Part-IIB-Notes/4F10.tex`, `MLMI13`, `dl_for_computer_vision`, UCL `COMP0084`, and UCL `comp0087`. Every symbol follows `02_NOTATION_AND_ANNOTATIONS.md`:

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Scalars & sizes | $N$ (docs / train pairs), $D$ (embedding dim), $T, L$ (sequence length), $B$ (minibatch / beam width), $|V|$ (vocabulary size), $|d|$ (document length) | `COMP0084` `D` for length, `N` for total tokens; `MLMI8` `I, J` source/target lengths, `N` beam width |
| Vectors & matrices | Column vectors $\mathbf{x}_t, \mathbf{h}_t, \mathbf{c}_t, \mathbf{q}, \mathbf{k}, \mathbf{v}$; matrices $\mathbf{W}, \mathbf{Q}, \mathbf{K}, \mathbf{V}$; transpose $\top$; Hadamard $\odot$ | Plain lowercase `h_j, z_j`; `A^T` vs `A'` transpose; `\circ` for Hadamard (`dl_for_cv`) |
| Model params / LR / reg | $\boldsymbol{\theta}$, learning rate $\eta_t$, regularization $\lambda$, temperature $\tau$, Dirichlet prior $\mu$ | `4F10` `\Theta`; `MLMI8/3` `\alpha` for penalty weight |
| Entropy & logs | $\ln$ = **nats** (ML/NLL/KL/BM25/Dirichlet QL/BLEU); $\log_2$ = **bits**; $\log_{10}$ = **IDF in `COMP0084` VSM** | Unstated log bases across `MLMI8` and `COMP0084` |
| Source / target MT sentences | Source $\mathbf{e}_0^I = (e_0, e_1, \dots, e_I)$ with $e_0 = \text{NULL}$ (IBM alignment); target/observed $\mathbf{f}_1^J$; alignments $\mathbf{a}_1^J$ with $a_j = i \iff e_i \leftrightarrow f_j$ | `MLMI8/2` uses $(s, t)$ vs `MLMI8/4` $(e_0^I, f_1^J)$ |
| Sequence indices in PyTorch | Batch-first `(B, L, D)` in Transformer labs; note legacy `nn.RNN` `(L, B, D)` default when adapting `rnn.py` | Unannotated tensor shapes in `transformers_model.py` |

> **Scope note on logarithms:** Whenever a logarithm appears in this chapter without an explicit subscript, read $\ln$ (natural log, units **nats**). Where `COMP0084` uses base-10 $\log_{10}$ for TF-IDF inverse document frequency, it is written explicitly as $\log_{10}$.

---

### 18.0.1 Backpropagation Through Time (BPTT) & Gradient Spectral Dynamics

Consider a vanilla Elman RNN processing input vectors $\mathbf{x}_1, \dots, \mathbf{x}_T \in \mathbb{R}^{D_x}$ with hidden state $\mathbf{h}_t \in \mathbb{R}^{D_h}$ and elementwise nonlinearity $\phi$ (typically $\tanh$):
$$\mathbf{a}_t = \mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h, \qquad \mathbf{h}_t = \phi(\mathbf{a}_t), \qquad \mathbf{y}_t = \mathbf{W}_{hy}\mathbf{h}_t + \mathbf{b}_y.$$

Given a total sequence loss $\mathcal{L} = \sum_{t=1}^T \mathcal{L}_t(\mathbf{y}_t, y_t)$, the gradient with respect to the recurrent weight matrix $\mathbf{W}_{hh} \in \mathbb{R}^{D_h \times D_h}$ accumulates contributions from every future step $t$ propagating backward to step $k \le t$:
$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}_{hh}} = \sum_{t=1}^T \sum_{k=1}^t \left(\frac{\partial \mathcal{L}_t}{\partial \mathbf{h}_t}\right)^\top \left(\prod_{s=k+1}^t \frac{\partial \mathbf{h}_s}{\partial \mathbf{h}_{s-1}}\right) \frac{\partial \mathbf{h}_k}{\partial \mathbf{W}_{hh}}.$$
(Here the product is ordered left-to-right from $s=t$ down to $s=k+1$, and equals $\mathbf{I}_{D_h}$ when $k=t$.)

Each single-step state-to-state Jacobian is
$$\mathbf{J}_s = \frac{\partial \mathbf{h}_s}{\partial \mathbf{h}_{s-1}} = \operatorname{diag}\!\big(\phi'(\mathbf{a}_s)\big)\,\mathbf{W}_{hh}.$$
Denoting $\gamma_\phi = \sup_a |\phi'(a)|$ (for $\tanh$, $\gamma_\phi = 1$; for logistic $\sigma$, $\gamma_\phi = \tfrac{1}{4}$), the submultiplicativity of the spectral norm $\|\cdot\|_2$ (Ch. 01) yields
$$\left\|\prod_{s=k+1}^t \mathbf{J}_s\right\|_2 \le \prod_{s=k+1}^t \|\operatorname{diag}(\phi'(\mathbf{a}_s))\|_2\,\|\mathbf{W}_{hh}\|_2 \le \big(\gamma_\phi\,\|\mathbf{W}_{hh}\|_2\big)^{t-k}.$$
More sharply, if $\mathbf{W}_{hh}$ is diagonalizable with largest singular value $\sigma_{\max}(\mathbf{W}_{hh}) = \|\mathbf{W}_{hh}\|_2$:
- **Vanishing gradients:** If $\gamma_\phi \sigma_{\max}(\mathbf{W}_{hh}) < 1$ (for instance, with sigmoid where $\gamma_\phi = 0.25$ and unit spectral norm, $0.25^{20} \approx 9.09 \times 10^{-13}$), long-range gradient signals shrink exponentially in the lag $\Delta = t - k$. Parameter updates become dominated by short-range dependencies.
- **Exploding gradients:** If $\gamma_\phi \sigma_{\max}(\mathbf{W}_{hh}) > 1$ (and active nonlinearities do not saturate), the Jacobian product can grow exponentially as $\Delta$ increases, causing numerical overflow and unstable SGD steps.

**Gradient norm clipping** mitigates exploding gradients without altering the update direction: for global gradient vector $\mathbf{g} = \nabla_{\boldsymbol{\theta}} \mathcal{L}$ and threshold $c > 0$,
$$\mathbf{g} \leftarrow \begin{cases} \mathbf{g} & \text{if } \|\mathbf{g}\|_2 \le c, \\ \dfrac{c}{\|\mathbf{g}\|_2}\,\mathbf{g} & \text{if } \|\mathbf{g}\|_2 > c. \end{cases}$$
Clipping cannot cure vanishing gradients; architectural gating (LSTM/GRU, §18.3.2) or direct additive attention paths (Transformers, §18.3.4) are required.

---

### 18.0.2 Variance Proof for Scaled Dot-Product Attention

Let query $\mathbf{q} \in \mathbb{R}^{d_k}$ and key $\mathbf{k} \in \mathbb{R}^{d_k}$ have independent components with zero mean and unit variance:
$$\mathbb{E}[q_m] = \mathbb{E}[k_m] = 0, \qquad \operatorname{Var}(q_m) = \operatorname{Var}(k_m) = 1 \qquad (m = 1, \dots, d_k).$$
Their unscaled dot product is $s = \mathbf{q}^\top\mathbf{k} = \sum_{m=1}^{d_k} q_m k_m$. By independence:
$$\mathbb{E}[s] = \sum_{m=1}^{d_k} \mathbb{E}[q_m]\mathbb{E}[k_m] = 0,$$
$$\operatorname{Var}(s) = \sum_{m=1}^{d_k} \operatorname{Var}(q_m k_m) = \sum_{m=1}^{d_k} \big(\mathbb{E}[q_m^2]\mathbb{E}[k_m^2] - \mathbb{E}[q_m]^2\mathbb{E}[k_m]^2\big) = \sum_{m=1}^{d_k} (1 \cdot 1 - 0) = d_k.$$
Thus the standard deviation of $s$ grows as $\sqrt{d_k}$. When $d_k$ is large (e.g., $d_k = 64 \implies \mathrm{std}(s) = 8$), logits fall far into the saturated tails of $\operatorname{softmax}(\mathbf{s})$, where the softmax Jacobian $\mathbf{J}_{\mathrm{sm}}(\mathbf{p}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ approaches $\mathbf{0}$ (since one entry $p_j \to 1$ and all others $p_i \to 0$).

Dividing by $\sqrt{d_k}$ restores unit variance independent of head dimension:
$$\operatorname{Var}\!\left(\frac{\mathbf{q}^\top\mathbf{k}}{\sqrt{d_k}}\right) = \frac{1}{d_k}\,\operatorname{Var}(\mathbf{q}^\top\mathbf{k}) = 1.$$
This keeps initial attention logits in the well-conditioned regime of $\operatorname{softmax}$ and prevents vanishing gradients at initialization.

---

### 18.0.3 Dirichlet–Multinomial Conjugacy & Language-Model Smoothing

From Ch. 09 (`M09`), suppose a document $d$ of length $|d|$ is generated by drawing word counts $\mathbf{c}_d = (c(w_1, d), \dots, c(w_{|V|}, d))$ from a Multinomial distribution with unknown unigram probabilities $\boldsymbol{\theta}_d \in \Delta_{|V|-1}$:
$$P(\mathbf{c}_d \mid \boldsymbol{\theta}_d) = \frac{|d|!}{\prod_{w \in V} c(w, d)!} \prod_{w \in V} \theta_{d,w}^{c(w, d)}.$$
Place a conjugate Dirichlet prior $\boldsymbol{\theta}_d \sim \operatorname{Dir}(\boldsymbol{\alpha})$ with concentration parameters $\alpha_w > 0$ and total mass $\alpha_0 = \sum_{w \in V} \alpha_w$:
$$p(\boldsymbol{\theta}_d \mid \boldsymbol{\alpha}) = \frac{\Gamma(\alpha_0)}{\prod_{w \in V} \Gamma(\alpha_w)} \prod_{w \in V} \theta_{d,w}^{\alpha_w - 1}.$$
Multiplying prior and likelihood gives the conjugate posterior $\boldsymbol{\theta}_d \mid \mathbf{c}_d \sim \operatorname{Dir}(\boldsymbol{\alpha} + \mathbf{c}_d)$. Its posterior predictive probability for observing word $w$ next is simply the posterior mean:
$$P(w \mid d) = \mathbb{E}[\theta_{d,w} \mid \mathbf{c}_d] = \frac{c(w, d) + \alpha_w}{|d| + \alpha_0}.$$
Three standard IR/NLP smoothing rules are exact special cases of this single formula:
1. **Laplace (add-1) smoothing:** $\alpha_w = 1$ for all $w \in V \implies \alpha_0 = |V|$, giving $P_{\mathrm{Lap}}(w \mid d) = \frac{c(w, d) + 1}{|d| + |V|}$.
2. **Lidstone (add-$\epsilon$) smoothing:** $\alpha_w = \epsilon > 0$ for all $w \in V \implies \alpha_0 = \epsilon |V|$, giving $P_{\mathrm{Lid}}(w \mid d) = \frac{c(w, d) + \epsilon}{|d| + \epsilon |V|}$.
3. **Dirichlet-prior smoothing (Zhai & Lafferty):** $\alpha_w = \mu\,P(w \mid \mathcal{C})$, where $\mu > 0$ is a pseudo-document length and $P(w \mid \mathcal{C}) = c(w, \mathcal{C}) / C$ is the collection background frequency ($C = \sum_{d \in \mathcal{C}} |d|$). Then $\alpha_0 = \mu$ and
   $$P_{\mathrm{Dir}}(w \mid d) = \frac{c(w, d) + \mu\,P(w \mid \mathcal{C})}{|d| + \mu}.$$
   Notice the interpolation form: $P_{\mathrm{Dir}}(w \mid d) = \frac{|d|}{|d|+\mu}\hat{P}_{\mathrm{MLE}}(w\mid d) + \frac{\mu}{|d|+\mu}P(w\mid \mathcal{C})$ — short documents rely heavily on the background corpus, while long documents trust their own empirical counts.

---

### 18.0.4 Power Laws (Zipf's Law) & the Exact Two-Tailed Sign Test

**Harmonic normalization (Zipf's Law):** Natural-language token frequencies exhibit heavy tails: if word types are sorted by decreasing corpus frequency with rank $k \in \{1, 2, \dots, |V|\}$, Zipf's distribution models relative frequency as
$$F(k; s, |V|) = \frac{k^{-s}}{H_{|V|, s}}, \qquad H_{|V|, s} = \sum_{i=1}^{|V|} i^{-s},$$
where $s > 0$ is the Zipf exponent (typically $s \approx 1$ for English text). Taking $\log_{10}$ gives a straight line on a log-log plot:
$$\log_{10} F(k; s, |V|) = -s \log_{10} k - \log_{10} H_{|V|, s}.$$

**Exact two-tailed Sign Test with tie-splitting (`MLMI13/Statistics.py`):** To compare two classifiers $A$ and $B$ evaluated on the *same* $M$ test instances (producing paired correctness indicators `+` / `-`), count:
- $n_+$: instances where $B$ is correct and $A$ is wrong (`A="-", B="+"`),
- $n_-$: instances where $A$ is correct and $B$ is wrong (`A="+", B="-"`),
- $t$: ties where $A$ and $B$ agree (both `"+"` or both `"-"`).

Under the null hypothesis $H_0$: both systems are equally likely to win a non-tied instance ($p = 0.5$). Following the conservative tie-splitting convention in `MLMI13/Statistics.py` (splitting ties evenly with ceiling rounding $\lceil t/2 \rceil$):
$$n = 2\lceil t/2 \rceil + n_+ + n_-, \qquad k = \lceil t/2 \rceil + \min(n_+, n_-).$$
The exact two-tailed $p$-value under $\mathrm{Binomial}(n, 0.5)$ is
$$p = \min\!\left(1,\; 2 \cdot 0.5^n \sum_{i=0}^{k} \binom{n}{i}\right).$$
*(Clamping to $1$ is essential: when $n$ is even and $k = n/2$, the doubled cumulative sum strictly exceeds $1$ because the central term $\binom{n}{n/2}$ is counted twice.)* Exact integer combinations $\binom{n}{i}$ computed with `decimal.Decimal` (or `math.comb` in Python 3.12) prevent floating-point overflow for large $n$ (e.g., $n = 2{,}000$ IMDB reviews).

---

## `18.1` Classical Information Retrieval: Zipf's Law, Inverted Index, TF-IDF, BM25 & Query Likelihood LMs

### 18.1.1 Text Preprocessing, Tokenization & Zipf's Law

An IR pipeline maps raw passages into normalized term sequences via:
1. **Case folding & tokenization:** Extract word tokens reliably while stripping surrounding punctuation.
   - *Bug in `COMP0084/task1.py` (`E-P0-32`):* splitting on whitespace with `RegexpTokenizer(r'\s+', gaps=True)` and filtering `if token.isalpha()` silently drops **every** word touching punctuation (`"hello,"`, `"world!"`, `"NLP—it's"`). Use a word-matching regex instead: `re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())` (or `nltk.RegexpTokenizer(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")`).
2. **Optional stop-word removal & lemmatization / stemming:** High-frequency closed-class words (`the`, `is`, `of`) carry low discriminative value; lemmatization maps inflected forms to dictionary lemmas (`studies` $\to$ `study`), whereas stemming heuristically strips suffixes (`PorterStemmer`).
3. **Empirical vs. Zipfian distribution:** Fit exponent $s$ by OLS on $(\log_{10} k, \log_{10} \hat{f}_k)$ after removing rank outliers. In real English corpora, top-rank stop words bend the curve downward at very small $k$ (captured by the Mandelbrot shift $(k + q)^{-s}$), and hapax legomena (words occurring once) form a horizontal step at the tail.

---

### 18.1.2 Positional Inverted Index

Scanning all $N$ passages per query takes $\mathcal{O}(C)$ time where $C$ is total corpus tokens. A **positional inverted index** maps each vocabulary term $w \in V$ to a postings dictionary keyed by passage ID `pid`:
$$\mathcal{I}[w] = \big\{\,\mathrm{pid} \mapsto \big(c(w, d_{\mathrm{pid}}),\; [p_1, p_2, \dots, p_{c}]\big)\,\big\},$$
where $[p_1, \dots, p_c]$ are the 0-indexed token positions of $w$ in $d_{\mathrm{pid}}$. This supports:
- Boolean / ranked retrieval in time proportional to the sum of postings list lengths of query terms,
- Exact phrase and proximity queries (`"machine" NEAR/1 "learning"` iff $p_{\text{learning}} - p_{\text{machine}} = 1$).

*Implementation fixes vs. `COMP0084/task2.py` (`E-P0-32`):*
1. Replace `if term not in vocab:` (where `vocab` is a Python `list`, giving $\mathcal{O}(|V|)$ per token!) with a `set` (`O(1)` lookup).
2. Replace `passages.count(term)` and `passages.index(term)` (which is $\mathcal{O}(|d|^2)$ and only records the **first** occurrence!) with a single $\mathcal{O}(|d|)$ pass using `enumerate(tokens)` that appends every position index.

---

### 18.1.3 Vector Space Model (TF-IDF Cosine Similarity)

Each document $d$ and query $q$ is represented as a sparse vector in $\mathbb{R}^{|V|}$ weighted by **Term Frequency × Inverse Document Frequency**. Following `COMP0084/task3.py`:
$$\mathrm{tf}(w, d) = \frac{c(w, d)}{|d|}, \qquad \mathrm{idf}(w) = \log_{10}\!\left(\frac{N}{n_w}\right), \qquad v_{d, w} = \mathrm{tf}(w, d)\cdot\mathrm{idf}(w),$$
where $N$ is the number of indexed passages and $n_w = |\mathcal{I}[w]|$ is the document frequency (number of passages containing $w$). Note that $\mathrm{idf}(w) = 0$ if $w$ appears in every passage ($n_w = N$).

Query terms use their own normalized frequency $\mathrm{tf}(w, q) = c(w, q)/|q|$ multiplied by the **passage collection's** $\mathrm{idf}(w)$ (skipping out-of-vocabulary query terms). Relevance is scored by cosine similarity (length-invariant inner product):
$$\mathrm{sim}_{\cos}(q, d) = \frac{\mathbf{v}_q^\top \mathbf{v}_d}{\|\mathbf{v}_q\|_2\,\|\mathbf{v}_d\|_2} = \frac{\sum_{w \in q \cap d} v_{q, w}\,v_{d, w}}{\sqrt{\sum_w v_{q, w}^2}\,\sqrt{\sum_w v_{d, w}^2}},$$
returning $0$ if either vector has zero norm.

---

### 18.1.4 Okapi BM25

Linear TF over-rewards documents that repeat a single query term excessively, and cosine normalization can over-penalize long multi-topic documents. **Okapi BM25** (derived from the Probabilistic Ranking Principle / 2-Poisson approximation) introduces **sublinear TF saturation** and **tunable document-length normalization**:
$$\mathrm{BM25}(q, d) = \sum_{w \in \operatorname{unique}(q)} \mathrm{IDF}_{\mathrm{RSJ}}(w) \cdot \frac{(k_1 + 1)\,f_{w,d}}{K_d + f_{w,d}} \cdot \frac{(k_2 + 1)\,qf_w}{k_2 + qf_w},$$
where:
- $f_{w,d} = c(w, d)$ is term frequency in document $d$,
- $qf_w = c(w, q)$ is term frequency in query $q$,
- $K_d = k_1\!\left((1 - b) + b\,\dfrac{|d|}{\mathrm{avdl}}\right)$, with average document length $\mathrm{avdl} = \frac{1}{N}\sum_{d} |d|$,
- standard hyperparameters (`COMP0084`): $k_1 = 1.2$ (controls TF saturation; as $f_{w,d}\to\infty$, the document TF factor saturates at $k_1 + 1 = 2.2$), $k_2 = 100$ (query TF saturation), and $b = 0.75$ (length normalization strength; $b=0$ disables length normalization, $b=1$ applies full proportional normalization),
- classic Robertson–Spärck Jones IDF (with zero relevance information, $r_w = R = 0$):
  $$\mathrm{IDF}_{\mathrm{RSJ}}(w) = \ln\!\left(\frac{N - n_w + 0.5}{n_w + 0.5}\right).$$

**Negative-IDF edge case & Lucene variant:** When $n_w > N/2$, $\mathrm{IDF}_{\mathrm{RSJ}}(w) < 0$ (common in tiny corpora or stop words), meaning a document *containing* a frequent query term scores *worse* than one omitting it! Production engines (e.g., Apache Lucene) use the guaranteed non-negative variant:
$$\mathrm{IDF}_{\mathrm{Lucene}}(w) = \ln\!\left(1 + \frac{N - n_w + 0.5}{n_w + 0.5}\right) > 0.$$

**Two critical bugs fixed from `COMP0084/task3.py` (`E-P0-32`):**
1. **Repeated-query-term double-counting:** The original loop `for term in query:` sums over *tokens* rather than *unique terms* while *already* multiplying by `qfi = query.count(term)`. A query term occurring $m$ times is therefore weighted by $m \cdot \frac{(k_2+1)m}{k_2+m} \approx m^2$! Iterate over `q_counts = Counter(query)` (`for term, qfi in q_counts.items():`).
2. **Global variable leak:** Line 105 reads global `inverted_index[term]` instead of the function parameter `p_inverted_index[term]`.

---

### 18.1.5 Query Likelihood Language Models (Laplace, Lidstone, Dirichlet)

The **Query Likelihood (QL)** model ranks documents by the log probability that document $d$'s unigram language model generates the query $q$:
$$\ln P(q \mid d) = \sum_{w \in q} \ln P(w \mid d) = \sum_{w \in \operatorname{unique}(q)} qf_w \ln P(w \mid d).$$
Under raw MLE ($\hat{P}(w \mid d) = c(w, d)/|d|$), any single missing query word sets $\ln P(q \mid d) = -\infty$. Applying the Dirichlet–Multinomial smoothing from §18.0.3 gives:
- **Laplace:** $\ln P_{\mathrm{Lap}}(w \mid d) = \ln \dfrac{c(w, d) + 1}{|d| + |V|}$,
- **Lidstone ($\epsilon = 0.1$):** $\ln P_{\mathrm{Lid}}(w \mid d) = \ln \dfrac{c(w, d) + \epsilon}{|d| + \epsilon |V|}$,
- **Dirichlet ($\mu = 50$):** $\ln P_{\mathrm{Dir}}(w \mid d) = \ln \dfrac{c(w, d) + \mu\,c(w, \mathcal{C})/C}{|d| + \mu}$.

**OOV query-term failure fixed from `COMP0084/task4.py` (`E-P0-32`):** For an out-of-vocabulary query word ($w \notin \mathcal{I}$), $c(w, d) = 0$ and $c(w, \mathcal{C}) = 0$, so Dirichlet assigns `num / dom == 0`. `task4.py` executes `score = -float('inf'); break`, discarding all matched query terms and collapsing **every** passage score to `-inf` (random ranking)! **Fix:** Skip terms absent from the collection background ($c(w, \mathcal{C}) = 0$) — since the same OOV term is missing from every document, skipping preserves exact relative ranking — or apply a fixed tiny background floor $\varepsilon_{\mathrm{oov}} > 0$ (e.g., $10^{-6}$). Also pass `candidate_passages` explicitly rather than reading a module global.

---

### Worked Example 18.1 — Complete Classical IR Comparison on a 3-Passage Corpus

Consider $N = 3$ tokenized passages:
- $d_1$: `["cat", "sat", "mat", "cat"]` ($|d_1| = 4$)
- $d_2$: `["cat", "dog", "bird"]` ($|d_2| = 3$)
- $d_3$: `["dog", "bark", "loud", "park", "mat"]` ($|d_3| = 5$)

Here $C = 4 + 3 + 5 = 12$, $\mathrm{avdl} = 12/3 = 4.0$, and $|V| = 8$ (`bark, bird, cat, dog, loud, mat, park, sat`).

**Step 1 — Positional inverted index (sample entries):**
- $\mathcal{I}[\text{"cat"}] = \{1 \mapsto (2, [0, 3]),\; 2 \mapsto (1, [0])\}$ ($n_{\text{cat}} = 2$, $c(\text{cat},\mathcal{C}) = 3$).
- $\mathcal{I}[\text{"mat"}] = \{1 \mapsto (1, [2]),\; 3 \mapsto (1, [4])\}$ ($n_{\text{mat}} = 2$).
- Zipf sanity check ($s = 1$, $|V| = 8$): harmonic sum $H_{8,1} = \sum_{i=1}^8 i^{-1} = 2.717857$, so $F(1) = 0.367937$, $F(2) = 0.183968$, $F(8) = 0.045992$.

**Step 2 — TF-IDF Cosine Similarity on $q_1 = [\text{"cat"}, \text{"cat"}, \text{"dog"}]$:**
- $\mathrm{idf}(\text{cat}) = \mathrm{idf}(\text{dog}) = \mathrm{idf}(\text{mat}) = \log_{10}(3/2) = 0.176091$.
- $\mathrm{idf}(\text{sat}) = \mathrm{idf}(\text{bird}) = \mathrm{idf}(\text{bark}) = \mathrm{idf}(\text{loud}) = \mathrm{idf}(\text{park}) = \log_{10}(3/1) = 0.477121$.
- Query vector: $v_{q_1,\text{cat}} = \frac{2}{3}(0.176091) = 0.117394$, $v_{q_1,\text{dog}} = \frac{1}{3}(0.176091) = 0.058697$.
- Document vectors & cosine scores:
  - $d_1$: `cat: 0.088046, sat: 0.119280, mat: 0.044023` $\implies \mathrm{sim}_{\cos}(q_1, d_1) = \mathbf{0.509204}$.
  - $d_2$: `cat: 0.058697, dog: 0.058697, bird: 0.159040` $\implies \mathrm{sim}_{\cos}(q_1, d_2) = \mathbf{0.438964}$.
  - $d_3$: `dog: 0.035218, mat: 0.035218, bark/loud/park: 0.095424` $\implies \mathrm{sim}_{\cos}(q_1, d_3) = \mathbf{0.091241}$.

**Step 3 — Okapi BM25 on $q_1$ ($k_1=1.2, k_2=100, b=0.75$): Buggy Double-Count vs. Fixed:**
First, $K_1 = 1.2(0.25 + 0.75\cdot 4/4) = 1.2000$, $K_2 = 1.2(0.25 + 0.75\cdot 3/4) = 0.9750$, $K_3 = 1.2(0.25 + 0.75\cdot 5/4) = 1.4250$. Notice $n_{\text{cat}} = n_{\text{dog}} = 2 > N/2 = 1.5$:
- Under classic RSJ $\mathrm{IDF}_{\mathrm{RSJ}} = \ln((3-2+0.5)/(2+0.5)) = \ln(0.6) = -0.510826$ (negative!).
- Under Lucene $\mathrm{IDF}_{\mathrm{Lucene}} = \ln(1 + 0.6) = \ln(1.6) = +0.470004$ (positive).

| Doc | $K_d$ | RSJ Fixed | RSJ Buggy (`task3.py`) | Lucene Fixed | Lucene Buggy |
|---|---:|---:|---:|---:|---:|
| $d_1$ | $1.2000$ | $-1.390998$ | $-2.781996$ | $1.279838$ | $2.559677$ |
| $d_2$ | $0.9750$ | $-1.695906$ | $-2.822790$ | $\mathbf{1.560379}$ | $2.597210$ |
| $d_3$ | $1.4250$ | $-0.463429$ | $-0.463429$ | $0.426395$ | $0.426395$ |

Look at how severe the `task3.py` bug is: `"cat"` is counted **twice** in $d_1$ and $d_2$ (doubling $d_1$'s score from $1.279838$ to $2.559677$, nearly erasing $d_2$'s advantage for matching *both* query terms!). Notice also how raw RSJ inverts the ranking on tiny corpora when $n_w > N/2$, rewarding $d_3$ for matching only 1 term.

**Step 4 — Query Likelihood Smoothing on $q_2 = [\text{"cat"}, \text{"quantum"}]$ (OOV Term `"quantum"`):**
Here $c(\text{cat}, \mathcal{C}) = 3 \implies P(\text{cat}\mid\mathcal{C}) = 3/12 = 0.25$, while $c(\text{quantum}, \mathcal{C}) = 0$.

| Doc ($|d|$) | Laplace ($\epsilon=1$) $\ln P(q_2\mid d)$ | Lidstone ($\epsilon=0.1$) $\ln P(q_2\mid d)$ | Dirichlet ($\mu=50$) OOV-skip | Dirichlet ($\mu=50$, floor $10^{-6}$) | Broken `task4.py` |
|---|---:|---:|---:|---:|---:|
| $d_1$ ($4$) | $\ln(0.25)+\ln(1/12) = \mathbf{-3.871201}$ | $\ln(0.4375)+\ln(0.020833) = \mathbf{-4.697880}$ | $\ln(0.268519) = \mathbf{-1.314835}$ | $-15.130346$ | $-\infty$ |
| $d_2$ ($3$) | $\ln(2/11)+\ln(1/11) = -4.102643$ | $\ln(0.289474)+\ln(0.026316) = -4.877277$ | $\ln(0.254717) = -1.367602$ | $-15.183113$ | $-\infty$ |
| $d_3$ ($5$) | $\ln(1/13)+\ln(1/13) = -5.129899$ | $\ln(0.017241)+\ln(0.017241) = -8.120886$ | $\ln(0.227273) = -1.481605$ | $-15.297115$ | $-\infty$ |

Every smoothed, OOV-safe model correctly ranks $d_1 \succ d_2 \succ d_3$ (adding a constant $\ln(10^{-6}) = -13.815511$ shifts all scores equally and preserves the exact ranking), whereas `task4.py` collapses all three to $-\infty$.

---

## `18.2` Sentiment Analysis: Lexicon, Multinomial NB, $n$-grams/POS, SVM, Doc2Vec & Exact Sign Test

### 18.2.1 Lexicon-Based Sentiment Classification (`MLMI13/Lexicon.py`)

Given a dictionary mapping word types to polarity and subjectivity strength (MPQA `sent_lexicon` format: `type=weaksubj len=1 word1=bad pos1=adj stemmed1=n priorpolarity=negative`):
- **Token-only scoring (`magnitude=False`):** each positive token contributes $+1$, each negative token $-1$, neutral $0$.
- **Magnitude-weighted scoring (`magnitude=True`):** weight `weaksubj` by $1$ and `strongsubj` by $2$ (or a tuned factor).
- **Bias-offset decision rule:** Empirical movie reviews (`MLMI13/practical.py` L19–21) contain ~7.13 more positive lexicon tokens than negative ones on average; thus compare total score $S(d)$ against a threshold $\tau$ (e.g., $\tau = 8$): predict `POS` iff $S(d) \ge \tau$, else `NEG`.

*Critical docstring/code mismatch fixed (`E-P0-23`, `MLMI13/Lexicon.py` L19 vs. L25):*
- `get_lexicon_dict()` stores `lexicon_dict[word] = [magnitude, polarity]` (e.g., `["weaksubj", "negative"]`),
- `classify()`'s docstring claims `[polarity_info, magnitude_info]` (e.g., `["negative", "strongsubj"]`) — **reversed indices**! Standardize on a `NamedTuple` or `(polarity, magnitude)` tuple consistently across both methods (and remove the duplicate `from Analysis import Evaluation` on L1–2).

---

### 18.2.2 Multinomial Naive Bayes for Text

Let $\mathcal{C} = \{\mathrm{POS}, \mathrm{NEG}\}$ be the class set and a document $d = (w_1, \dots, w_L)$ be treated as a bag of tokens (conditionally independent given class $c$). By Bayes' rule in log space (preventing floating-point underflow on long reviews):
$$\hat{c}(d) = \arg\max_{c \in \mathcal{C}} \left[ \ln \hat{P}(c) + \sum_{t=1}^L \ln \hat{P}(w_t \mid c) \right].$$
- **Class prior:** $\hat{P}(c) = N_c / N$ (number of training documents in class $c$ divided by total training documents $N$).
- **Unsmoothed MLE conditional:** $\hat{P}_{\mathrm{MLE}}(w \mid c) = \dfrac{\mathrm{count}(w, c)}{\sum_{w' \in V} \mathrm{count}(w', c)}$. A single word $w \in V$ absent from class $c$ yields $\hat{P}_{\mathrm{MLE}}(w \mid c) = 0 \implies \ln 0 = -\infty$, vetoing every other word in the review.
- **Laplace (add-1) smoothed conditional:** Adding a $\operatorname{Dir}(\mathbf{1})$ prior over the training vocabulary $V$ (§18.0.3) gives
  $$\hat{P}_{\mathrm{Lap}}(w \mid c) = \frac{\mathrm{count}(w, c) + 1}{\left(\sum_{w' \in V} \mathrm{count}(w', c)\right) + |V|}.$$
  Verify normalization: summing over all $w \in V$ yields $\frac{\sum \mathrm{count}(w,c) + |V|}{\sum \mathrm{count}(w,c) + |V|} = 1$. Any unseen test token outside $V$ is skipped consistently across all classes (equivalent to multiplying every class posterior by a constant).

---

### 18.2.3 Feature Engineering: Stemming, $n$-grams, POS Tags & SVMs

Following `MLMI13` (Pang, Lee & Vaithyanathan, 2002):
- **Porter stemming:** Reduces morphological variants (`acting`, `acted`, `acts` $\to$ `act`), shrinking $|V|$ and reducing sparsity in NB/SVM.
- **$n$-grams:** Adding contiguous bigrams $(w_{t-1}, w_t)$ and trigrams $(w_{t-2}, w_{t-1}, w_t)$ captures local negation and sentiment composition (`("not", "good")`, `("very", "bad")`) that unigram bag-of-words destroys.
- **POS tagging & open-class filtering:** Attaching Penn Treebank POS tags as tuples `(word, tag)` disambiguates word sense (`("like", "VB")` vs. `("like", "IN")`). Setting `discard_closed_class=True` retains only open-class content words whose tag prefix lies in `{"NN", "JJ", "RB", "VB"}` (nouns, adjectives, adverbs, verbs).
- **Support Vector Machine (`SVMText`):** Represent each review as a sparse binary presence or count vector $\boldsymbol{\phi}(d) \in \mathbb{R}^{|V|}$ (note: binary presence often outperforms raw counts for short sentiment reviews; see Ch. 07 for primal/dual soft-margin SVM QP).

*Critical official starter bug fixed (`E-P0-23`, `MLMI13/Classifiers.py` L161–164):*
```python
# BUGGY upstream starter code in SVMText.extractReviewTokens:
if self.bigrams:
    for bigram in ngrams(review, 2): text.append(term)    # appends last unigram!
if self.trigrams:
    for trigram in ngrams(review, 3): text.append(term)   # also crashes on empty review!
```
If `review` is non-empty, every bigram and trigram silently appends `term` (the leftover final unigram from the preceding loop), completely corrupting $n$-gram features; if `review` is empty and `bigrams=True`, it raises `UnboundLocalError` (though `ngrams([], 2)` is empty, any guard should be explicit). **Fix:** append `bigram` and `trigram` directly, and return `[]` early when `not review`.

---

### 18.2.4 Distributed Document Embeddings (Doc2Vec)

Bag-of-words vectors live in high-dimensional sparse space $\mathbb{R}^{|V|}$ with zero notion of semantic similarity (`good` $\perp$ `great`). **Doc2Vec** (Le & Mikolov, 2014) learns dense document vectors $\mathbf{d}_i \in \mathbb{R}^D$ alongside word embeddings $\mathbf{w}_t \in \mathbb{R}^D$:
- **PV-DM (Distributed Memory):** Predict target word $w_t$ from a context window of surrounding words concatenated or averaged with the paragraph ID vector $\mathbf{d}_i$.
- **PV-DBOW (Distributed Bag of Words):** Predict randomly sampled words in document $i$ purely from $\mathbf{d}_i$ (faster, mirrors Skip-Gram).

In `MLMI13/Extensions.py`, inferred document vectors are min–max rescaled to $[-1, 1]$ per vector before feeding into `sklearn.svm.SVC`:
$$\tilde{v}_j = 2\,\frac{v_j - v_{\min}}{v_{\max} - v_{\min}} - 1 \qquad (\text{returning } \mathbf{0} \text{ if } v_{\max} = v_{\min}).$$

---

### 18.2.5 Cross-Validation Variance & Exact Sign Test

In 10-fold CV over $M$ balanced reviews, the overall accuracy is $\bar{a} = \frac{1}{M}\sum_{i=1}^M \mathbb{1}[\text{pred}_i = \text{`+'}]$, and the fold-level standard deviation is
$$s_{\mathrm{fold}} = \sqrt{\frac{1}{10}\sum_{f=0}^{9} (a_f - \bar{a})^2}.$$
*Bug fixed (`E-P2-14`, `MLMI13/Analysis.py` L31–36):* `for fold in range(0, len(self.predictions), fold_size):` executes **11 iterations** whenever `len(self.predictions) % 10 != 0` (the remainder slice is divided by full `fold_size` and then the sum is divided by `10.0`!). **Fix:** store per-fold accuracies explicitly during `crossValidate()`, or slice using exact fold boundaries.

Pairwise model comparisons (e.g., smoothed vs. unsmoothed NB, unigram vs. bigram, NB vs. SVM) must use the paired **exact two-tailed Sign Test** (§18.0.4) at $\alpha = 0.05$, never an unpaired $z$-test.

---

### Worked Example 18.2 — Smoothed Multinomial NB & Exact Sign Test

**Part A — Multinomial NB (4-review mini-corpus):**
- `POS` ($N_{\mathrm{POS}}=2$, 6 tokens total): `["good", "great", "film"]`, `["good", "film", "love"]`
- `NEG` ($N_{\mathrm{NEG}}=2$, 6 tokens total): `["bad", "boring", "film"]`, `["bad", "awful", "slow"]`

Vocabulary $V = \{\text{awful, bad, boring, film, good, great, love, slow}\}$ ($|V|=8$), equal priors $P(\mathrm{POS}) = P(\mathrm{NEG}) = 0.5$. Classify test review $d = [\text{"good"}, \text{"bad"}, \text{"great"}]$:

1. **Unsmoothed MLE:**
   - $\hat{P}_{\mathrm{MLE}}(\text{bad} \mid \mathrm{POS}) = 0/6 = 0 \implies$ joint score for `POS` $= 0$.
   - $\hat{P}_{\mathrm{MLE}}(\text{good} \mid \mathrm{NEG}) = 0/6 = 0$ and $\hat{P}_{\mathrm{MLE}}(\text{great} \mid \mathrm{NEG}) = 0/6 = 0 \implies$ joint score for `NEG` $= 0$.
   - **Result:** Complete tie at $0$ (arbitrary classification!).

2. **Laplace (add-1) smoothing** (denominator $6 + 8 = 14$ for both classes):
   - **POS:** $\ln(0.5) + \ln\!\left(\frac{2+1}{14}\right) + \ln\!\left(\frac{0+1}{14}\right) + \ln\!\left(\frac{1+1}{14}\right) = -0.693147 - 1.540445 - 2.639057 - 1.945910 = \mathbf{-6.818560}$ ($e^{-6.818560} = 0.00109329$).
   - **NEG:** $\ln(0.5) + \ln\!\left(\frac{0+1}{14}\right) + \ln\!\left(\frac{2+1}{14}\right) + \ln\!\left(\frac{0+1}{14}\right) = -0.693147 - 2.639057 - 1.540445 - 2.639057 = \mathbf{-7.511707}$ ($e^{-7.511707} = 0.00054665$).
   - **Prediction:** `POS` (posterior probability ratio is exactly $2:1$, i.e. $P(\mathrm{POS}\mid d) = 2/3 \approx 0.667$).

**Part B — Exact Two-Tailed Sign Test with Tie-Splitting:**
Suppose two classifiers are compared on $20$ reviews with $t = 6$ ties, $n_+ = 12$ ($B$ wins), and $n_- = 2$ ($A$ wins):
$$n = 2\lceil 6/2 \rceil + 12 + 2 = 20, \qquad k = \lceil 6/2 \rceil + \min(12, 2) = 5.$$
Cumulative binomial sum:
$$\sum_{i=0}^{5} \binom{20}{i} = 1 + 20 + 190 + 1{,}140 + 4{,}845 + 15{,}504 = 21{,}700.$$
Exact two-tailed $p$-value:
$$p = \min\!\left(1,\; 2 \cdot 21{,}700 \cdot 0.5^{20}\right) = \frac{43{,}400}{1{,}048{,}576} = \mathbf{0.04138947} < 0.05 \implies \text{statistically significant!}$$
*(Sanity check on clamping: for $t = 4, n_+ = 3, n_- = 3$, $n = 10, k = 5$, and the unclamped formula yields $2\cdot 638 / 1024 = 1.246094$, which must be clamped to $1.0$.)*

---

## `18.3` RNN/GRU/LSTM, Attention, Stacked Transformer, Causal GPT, Decoding & OCR VLM

### 18.3.1 Recurrent Topologies: Elman, Jordan, Bidirectional & Stacked RNNs

- **Elman RNN:** Hidden state depends on previous hidden state: $\mathbf{h}_t = \mathbf{f}^h(\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{b}_h)$.
- **Jordan RNN:** Hidden state feeds back the previous *output* $\mathbf{y}_{t-1}$: $\mathbf{h}_t = \mathbf{f}^h(\mathbf{W}_{xh}\mathbf{x}_t + \mathbf{W}_{yh}\mathbf{y}_{t-1} + \mathbf{b}_h)$.
- **Bidirectional RNN (Bi-RNN):** Concatenates a forward state $\overrightarrow{\mathbf{h}_t}$ (reading $\mathbf{x}_{1:t}$) and a reverse state $\overleftarrow{\mathbf{h}_t}$ (reading $\mathbf{x}_{t:T}$): $\mathbf{h}_t^{\mathrm{bi}} = [\overrightarrow{\mathbf{h}_t}^\top,\; \overleftarrow{\mathbf{h}_t}^\top]^\top$. For full-sentence encoding, concatenate final endpoints $[\overrightarrow{\mathbf{h}_T}^\top,\; \overleftarrow{\mathbf{h}_1}^\top]^\top$.
- **Stacked (deep) RNN:** Layer $\ell \in \{1, \dots, L_{\mathrm{layers}}\}$ receives $\mathbf{h}_t^{(\ell-1)}$ as input and its own previous state $\mathbf{h}_{t-1}^{(\ell)}$ (with $\mathbf{h}_t^{(0)} = \mathbf{x}_t$).

---

### 18.3.2 Gated Recurrent Architectures: GRU, LSTM & Highway Networks

**Gated Recurrent Unit (GRU)** (standard Cho et al. / corrected `MLMI8/3` equations):
$$\begin{aligned}
\mathbf{r}_t &= \sigma(\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1} + \mathbf{b}_r) && \text{(reset gate)} \\
\mathbf{u}_t &= \sigma(\mathbf{W}_u \mathbf{x}_t + \mathbf{U}_u \mathbf{h}_{t-1} + \mathbf{b}_u) && \text{(update gate)} \\
\tilde{\mathbf{h}}_t &= \tanh\!\big(\mathbf{W}_h \mathbf{x}_t + \mathbf{U}_h (\mathbf{r}_t \odot \mathbf{h}_{t-1}) + \mathbf{b}_h\big) && \text{(candidate state)} \\
\mathbf{h}_t &= \mathbf{u}_t \odot \tilde{\mathbf{h}}_t + (\mathbf{1} - \mathbf{u}_t) \odot \mathbf{h}_{t-1} && \text{(linear interpolation).}
\end{aligned}$$
*(Note: `MLMI/4F10/02` writes the equivalent two-gate convention with $\mathbf{i}_f$ as reset and $\mathbf{i}_o$ as retain gate.)*

**Long Short-Term Memory (LSTM)** (with optional diagonal peephole matrices $\mathbf{W}_*^m$ from `MLMI/4F10/02`):
$$\begin{aligned}
\mathbf{f}_t &= \sigma(\mathbf{W}_{xf}\mathbf{x}_t + \mathbf{W}_{hf}\mathbf{h}_{t-1} + \mathbf{W}_f^m \mathbf{c}_{t-1} + \mathbf{b}_f) && \text{(forget gate } \in (0,1)^{D_h}\text{)} \\
\mathbf{i}_t &= \sigma(\mathbf{W}_{xi}\mathbf{x}_t + \mathbf{W}_{hi}\mathbf{h}_{t-1} + \mathbf{W}_i^m \mathbf{c}_{t-1} + \mathbf{b}_i) && \text{(input gate } \in (0,1)^{D_h}\text{)} \\
\tilde{\mathbf{c}}_t &= \tanh(\mathbf{W}_{xc}\mathbf{x}_t + \mathbf{W}_{hc}\mathbf{h}_{t-1} + \mathbf{b}_c) && \text{(candidate cell } \in (-1,1)^{D_h}\text{)} \\
\mathbf{c}_t &= \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t && \text{(cell update)} \\
\mathbf{o}_t &= \sigma(\mathbf{W}_{xo}\mathbf{x}_t + \mathbf{W}_{ho}\mathbf{h}_{t-1} + \mathbf{W}_o^m \mathbf{c}_t + \mathbf{b}_o) && \text{(output gate } \in (0,1)^{D_h}\text{)} \\
\mathbf{h}_t &= \mathbf{o}_t \odot \tanh(\mathbf{c}_t) && \text{(hidden state).}
\end{aligned}$$
Peephole matrices $\mathbf{W}_f^m, \mathbf{W}_i^m, \mathbf{W}_o^m$ are diagonal so each cell unit gates itself independently (setting them to $\mathbf{0}$ recovers the standard PyTorch `nn.LSTM`).

*Critical erratum fixed (`E-P0-22`, `dl_for_computer_vision/lecture_notes_2.ipynb` Cell 22):* The source notebook **swaps** the gate activations, writing $\mathbf{i}_t = \tanh(\cdot)$ and candidate $\mathbf{c}_t = \sigma(\cdot)$! Gates must use sigmoid $\sigma(\cdot) \in (0,1)$ so they scale cleanly between "closed" ($0$) and "open" ($1$), whereas the candidate state uses $\tanh(\cdot) \in (-1,1)$ so memory contents can be incremented or decremented.

**Constant Error Carousel (CEC) intuition:** Differentiating $\mathbf{c}_t$ w.r.t. $\mathbf{c}_{t-1}$ (without peepholes) gives the dominant additive highway term
$$\frac{\partial \mathbf{c}_t}{\partial \mathbf{c}_{t-1}} = \operatorname{diag}(\mathbf{f}_t) + \text{indirect gate paths}.$$
When $\mathbf{f}_t \approx \mathbf{1}$, gradients flow across dozens of time steps with near-unit gain instead of decaying exponentially through repeated $\mathbf{W}_{hh}$ multiplications.

**Highway connections** apply the same gating idea across depth (comparing against ResNet $\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$):
$$\mathbf{t}(\mathbf{x}) = \sigma(\mathbf{W}_t\mathbf{x} + \mathbf{b}_t), \qquad \mathbf{y} = \mathbf{t}(\mathbf{x}) \odot \mathcal{F}(\mathbf{x}) + (\mathbf{1} - \mathbf{t}(\mathbf{x})) \odot \mathbf{x}.$$

---

### 18.3.3 Sequence-to-Sequence Attention (Bahdanau & Luong)

A fixed-length encoder bottleneck $\mathbf{c} = \mathbf{h}_{T_s}$ forces an entire source sentence into one vector. Attention computes a dynamic, step-specific context vector $\mathbf{c}_j$ over all encoder states $\mathbf{h}_1, \dots, \mathbf{h}_{T_s}$ given decoder state query $\mathbf{s}$ ($\mathbf{s} = \tilde{\mathbf{h}}_{j-1}$ in Bahdanau; $\mathbf{s} = \tilde{\mathbf{h}}_j$ in Luong global attention):
$$e_{j, i} = \mathrm{score}(\mathbf{s}, \mathbf{h}_i), \qquad \alpha_{j, i} = \frac{\exp(e_{j, i})}{\sum_{r=1}^{T_s} \exp(e_{j, r})}, \qquad \mathbf{c}_j = \sum_{i=1}^{T_s} \alpha_{j, i}\,\mathbf{h}_i.$$
Standard scoring functions:
- **Dot-product (Luong dot):** $e_{j,i} = \mathbf{s}^\top\mathbf{h}_i$ (requires matching dimensions).
- **Multiplicative / General (Luong general, `4F10/02`):** $e_{j,i} = \mathbf{s}^\top \mathbf{W}_a \mathbf{h}_i$.
- **Additive (Bahdanau):** $e_{j,i} = \mathbf{v}_a^\top \tanh(\mathbf{W}_s \mathbf{s} + \mathbf{W}_h \mathbf{h}_i)$.
- **Scaled dot-product:** $e_{j,i} = \mathbf{s}^\top \mathbf{h}_i / \sqrt{d_k}$ (§18.0.2).

*Concat decoder variant (`Part-IIB-Notes/4F10.tex`, Tripos 2023):* Update $\tilde{\mathbf{h}}_j = \mathcal{F}_q(y_{j-1}, \tilde{\mathbf{h}}_{j-1})$, compute $\mathbf{c}_j$, and predict the next token from the concatenation $[\mathbf{c}_j^\top,\; \tilde{\mathbf{h}}_j^\top]^\top$ (matching Luong's $\tanh(\mathbf{W}_c[\mathbf{c}_j; \tilde{\mathbf{h}}_j])$ attentional hidden state).

---

### 18.3.4 The Stacked Transformer Architecture

Because self-attention is permutation-equivariant and has no recurrence, Transformers require explicit **positional encodings** and process all $L$ tokens in parallel.

**1. Positional Encodings (1D Sinusoidal & 2D Fourier):**
- *1D sinusoidal (`SequencePosition`):* For position $i \in \{0, \dots, L-1\}$ and channel index $m \in \{0, \dots, D/2 - 1\}$ with frequencies $\omega_m = 10000^{-2m/D}$:
  $$\mathrm{PE}(i)_{2m} = \sin(i\,\omega_m), \qquad \mathrm{PE}(i)_{2m+1} = \cos(i\,\omega_m).$$
  Relative shifts $i + \Delta$ correspond to linear orthogonal rotations of $\mathrm{PE}(i)$.
- *2D Fourier features (`GridPosition` for images/patches):* Normalized coordinates $(u, v) \in [0, 2]^2$ projected onto axis-aligned dyadic frequencies $f_m = 2^{m\sigma / (D/2)}$ (or $2^{m\sigma/D}-1$ in `nb2` C30), returning $[\cos(\pi \mathbf{u}^\top \mathbf{B}),\; \sin(\pi \mathbf{u}^\top \mathbf{B})]$.
  - *Bug fixed (`E-P0-21`, `transformers_model.py` L788):* `generate_2d_frequencies()` returns `(a_values, b_values)`, so assigning `self.b_values = generate_2d_frequencies(...)` stores a **tuple** and crashes with `TypeError` during matrix multiplication! Unpack `_, self.b_values = generate_2d_frequencies(...)` (and register it as a buffer!).

**2. Multi-Head Scaled Dot-Product Attention (MHSA):**
Given queries $\mathbf{X}_q \in \mathbb{R}^{L_q \times D}$, keys $\mathbf{X}_k \in \mathbb{R}^{L_k \times D}$, and values $\mathbf{X}_v \in \mathbb{R}^{L_k \times D}$, partition $D = H\,d_k$ across $H$ heads. For each head $h = 1, \dots, H$:
$$\mathbf{Q}^{(h)} = \mathbf{X}_q\mathbf{W}_q^{(h)},\quad \mathbf{K}^{(h)} = \mathbf{X}_k\mathbf{W}_k^{(h)},\quad \mathbf{V}^{(h)} = \mathbf{X}_v\mathbf{W}_v^{(h)} \in \mathbb{R}^{L \times d_k},$$
$$\mathrm{Attn}^{(h)}(\mathbf{Q}^{(h)}, \mathbf{K}^{(h)}, \mathbf{V}^{(h)}) = \operatorname{softmax}\!\left(\frac{\mathbf{Q}^{(h)}(\mathbf{K}^{(h)})^\top}{\sqrt{d_k}} + \mathbf{M}\right)\mathbf{V}^{(h)},$$
$$\mathrm{MHSA}(\mathbf{X}_q, \mathbf{X}_k, \mathbf{X}_v) = \big[\mathrm{Attn}^{(1)}, \dots, \mathrm{Attn}^{(H)}\big]\mathbf{W}_o \in \mathbb{R}^{L_q \times D}.$$
Three mask / input modes define the Transformer:
- **Encoder Self-Attention:** $\mathbf{X}_q = \mathbf{X}_k = \mathbf{X}_v$, mask $\mathbf{M} = \mathbf{0}$ (full bidirectional context).
- **Masked (Causal) Self-Attention:** $\mathbf{X}_q = \mathbf{X}_k = \mathbf{X}_v$, $M_{ij} = 0$ for $j \le i$ and $M_{ij} = -\infty$ for $j > i$, forcing attention weights $\alpha_{ij} = 0$ on future tokens (use `-torch.finfo(logits.dtype).min` or `masked_fill(mask, float('-inf'))` so fp16/bf16 never underflows differently).
- **Cross-Attention:** $\mathbf{X}_q$ from decoder hidden states, $\mathbf{X}_k = \mathbf{X}_v$ from the *final* stacked encoder output $\mathbf{H}_{\mathrm{enc}}^{(L_{\mathrm{blocks}})}$, $\mathbf{M} = \mathbf{0}$.

**3. Layer Normalization & GELU Feedforward Network:**
For a single token vector $\mathbf{y} \in \mathbb{R}^D$, **LayerNorm** normalizes across the $D$ feature channels (independent of batch size $B$):
$$\mu = \frac{1}{D}\sum_{j=1}^D y_j, \qquad \sigma = \sqrt{\frac{1}{D}\sum_{j=1}^D (y_j - \mu)^2 + \varepsilon}, \qquad \mathrm{LN}(\mathbf{y}) = \boldsymbol{\gamma} \odot \frac{\mathbf{y} - \mu}{\sigma} + \boldsymbol{\beta}.$$
*Critical erratum fixed (`E-P0-22`, `dl_for_computer_vision/lecture_notes_2.ipynb` Cell 35):* The notebook writes $\sigma_d = \sqrt{\frac{1}{N}(\sum_i y_d^i - \mu_d)^2}$, placing the square **outside** the sum! Because $\sum_i (y_d^i - \mu_d) \equiv 0$, that buggy formula evaluates to $\mathbf{0}$ for *every* input vector.

The position-wise FFN expands $D \to rD \to D$ (typically $r = 4$) using **GELU**:
$$\mathrm{GELU}(x) = x\,\Phi(x) = \frac{x}{2}\left[1 + \operatorname{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right].$$
Two residual placements exist: **Post-LN** $\mathbf{x} \leftarrow \mathrm{LN}(\mathbf{x} + \mathrm{Dropout}(\mathrm{Sublayer}(\mathbf{x})))$ (original Vaswani et al. / `transformers_model.py`, sensitive to LR warmup) and **Pre-LN** $\mathbf{x} \leftarrow \mathbf{x} + \mathrm{Dropout}(\mathrm{Sublayer}(\mathrm{LN}(\mathbf{x})))$ (modern GPT/LLaMA default, cleaner residual gradient highway).

**4. Complexity & Path-Length Comparison (Sequence Length $L$, Model Dim $D$):**

| Architecture | Time / Layer | Sequential Ops | Max Path Length | Parallelizable Training? |
|---|---|---|---|---|
| RNN / LSTM / GRU | $\mathcal{O}(L D^2)$ | $\mathcal{O}(L)$ | $\mathcal{O}(L)$ | No (sequential in $L$) |
| Transformer Self-Attention | $\mathcal{O}(L^2 D)$ | $\mathcal{O}(1)$ | $\mathcal{O}(1)$ | **Yes** (fully parallel in $L$) |

*Critical architecture bug fixed (`E-P0-21`, `transformers_model.py` L522–524):*
```python
# BUGGY upstream Transformer.forward: runs 6 parallel 1-layer encoders!
for enc, dec in zip(self.encoder_blocks, self.decoder_blocks):
    key_value = enc(input_tokens)                           # input_tokens NEVER updated!
    output_tokens = dec(output_tokens, key_value, key_value)
```
Each decoder layer only saw a 1-layer encoding of the raw input. **Fix:** Run the encoder stack sequentially *first*, reassigning `input_tokens = enc(input_tokens)` at every layer, then pass the final `memory = input_tokens` as `(K, V)` into every decoder layer!

---

### 18.3.5 Teacher Forcing, Exposure Bias & Autoregressive Decoding

**Teacher forcing** feeds the ground-truth shifted prefix $\mathbf{y}_{i, 1:j-1}$ into the decoder at step $j$ during training, enabling $\mathcal{O}(1)$-depth parallel training across all target positions $j=1,\dots,J$. The training loss is the **negative log-likelihood (cross-entropy)** over vocabulary $V$:
$$\mathcal{L}(\boldsymbol{\theta}) = -\sum_{i=1}^N \sum_{j=1}^J \sum_{k=1}^{|V|} \delta(w_k, y_{ij})\,\ln P(w_k \mid \mathbf{x}_{i, 1:L},\, \mathbf{y}_{i, 1:j-1};\,\boldsymbol{\theta}).$$
*Erratum fixed (`E-P0-14`, `Part-IIB-Notes/4F10.tex` L433):* The source omits the leading minus sign! Maximizing log-likelihood is equivalent to **minimizing** negative log-likelihood $-\sum \log P(\cdot) \ge 0$.

**Exposure bias:** At inference time, ground-truth prefixes are unavailable; the decoder conditions on its *own* past predictions $\hat{\mathbf{y}}_{1:j-1}$. Early mistakes push the decoder into unvisited prefix states, causing errors to compound.

Given next-token logits $\mathbf{z} \in \mathbb{R}^{|V|}$ at step $j$, decoding strategies trade off determinism, quality, and diversity:
1. **Greedy decoding:** $\hat{w}_j = \arg\max_k z_k$ (fast, locally optimal, often misses higher-probability sequences).
2. **Temperature scaling ($\tau > 0$):** $P_\tau(w_k) = \dfrac{\exp(z_k/\tau)}{\sum_m \exp(z_m/\tau)}$. As $\tau \to 0^+$, entropy $H \to 0$ (greedy); $\tau = 1$ recovers the model distribution; $\tau > 1$ flattens the distribution.
3. **Top-$K$ sampling:** Retain only the $K$ highest-probability tokens $\mathcal{S}_K$, zero out the rest, and renormalize: $P'(w) = P_\tau(w) / \sum_{u \in \mathcal{S}_K} P_\tau(u)$ for $w \in \mathcal{S}_K$.
4. **Top-$P$ (Nucleus) sampling:** Sort tokens descending by $P_\tau(w_{(1)}) \ge P_\tau(w_{(2)}) \ge \dots$, choose the smallest prefix set $\mathcal{S}_P = \{w_{(1)}, \dots, w_{(m)}\}$ such that $\sum_{r=1}^m P_\tau(w_{(r)}) \ge p_{\mathrm{thresh}}$, and renormalize over $\mathcal{S}_P$. Adapts dynamically to peaked vs. flat distributions.
5. **Beam search (width $B$):** Maintain the top-$B$ partial hypotheses scored by cumulative log-probability $s(\mathbf{y}_{1:j}) = \sum_{t=1}^j \ln P(y_t \mid \mathbf{y}_{<t}, \mathbf{x})$. At each step, expand every active hypothesis (not ending in `<eos>`) across the vocabulary, prune the union back to the top-$B$ hypotheses (deduplicating strings), and stop when all beams emit `<eos>` or reach max length. For comparing finished beams of unequal lengths, apply length normalization $s(\mathbf{y}) / |\mathbf{y}|^\alpha$ (e.g., $\alpha \in [0.6, 1.0]$).

---

### 18.3.6 Visual Sequence Models: Causal EMNIST GPT & Postcode OCR VLM

In `dl_for_computer_vision`, sequence models extend directly to 2D images via patch serialization:
- **EMNIST patch tokenization ($28\times 28$ image $\to 7\times 7$ grid of $4\times 4$ patches, $L=49$):** Each binary $4\times 4$ patch has **16 pixels**, yielding $2^{16} = 65{,}536$ possible binary patterns. *(Erratum fixed `E-P0-22`, `nb2` Cell 13: mistakenly states $2^{24} = 16{,}777{,}216$!)* Clustering 200,000 training patches via $K$-means into $K = 128$ codebook tokens enables discrete **decoder-only GPT** pretraining (with prepended `<start>` token and causal mask) and downstream fine-tuning.
- **Encoder–Decoder Postcode OCR VLM:** Encodes a $28\times 224$ synthetic handwritten UK postcode image (split into $7 \times 56$ patches of $4\times 4$ pixels) and autoregressively decodes up to 8 characters with Beam Search.
  - *Critical accuracy bug fixed (`E-P0-21`, `transformers_model.py` L585–587, L617, L642):*
    ```python
    # BUGGY upstream double-slice: drops 2 tokens instead of 1 (caps accuracy at 7/8 = 87.5%)!
    output = output[:, :-1]
    t = t[:, :-1]
    accuracy = compute_accuracy(output[:, :-1], t[:, :-1])  # SECOND slice!
    ```
    With target `[y, <eos>]` of length 9, one slice `[:, :-1]` recovers the 8 postcode tokens; the **second** slice drops the 8th character while lines 617 and 642 still divide by `total * dataset.output_max_length` (8), hard-capping reported accuracy at $7/8 = \mathbf{87.5\%}$!
  - *Additional fixes (`E-P0-21`):* prepend `dataset.start_token` in `postcodes_slider_data()` (L1628) before calling `net(x_input, y_input)`; remove trailing commas on `SupervisionKind` enum members (L358–359, which turned `0`/`1` into 1-tuples `(0,)`/`(1,)`); and fix `compute_accuracy` denominator (`actual_labels.numel()` when called standalone, keeping batch-summed accuracy consistent).

---

### Worked Example 18.3 — LSTM Gate Step, Causal SDPA, LayerNorm & Decoding

**Part A — Scalar LSTM Forward Step & Swapped-Activation Bug:**
Let $x_t = 1.0, h_{t-1} = 0.5, c_{t-1} = 1.0$ with pre-activations $z_f = 0.5(1) + 0.5(0.5) + 0.25 = 1.0$, $z_i = 1.0(1) + 0.2(0.5) - 0.1 = 1.0$, $z_c = 0.8(1) + 0.4(0.5) = 1.0$, $z_o = 0.4(1) + 0.6(0.5) + 0.3 = 1.0$.
- $f_t = \sigma(1) = 0.731059$, $i_t = \sigma(1) = 0.731059$, $\tilde{c}_t = \tanh(1) = 0.761594$, $o_t = \sigma(1) = 0.731059$.
- Cell update: $c_t = 0.731059(1.0) + 0.731059(0.761594) = \mathbf{1.287829}$.
- Hidden state: $h_t = 0.731059 \cdot \tanh(1.287829) = 0.731059(0.858557) = \mathbf{0.627655}$.
- *Swapped-gate failure (`E-P0-22`):* If instead $z_i = -1.0, z_c = +1.0$ (intending to keep the input gate nearly closed while proposing $+1$ content):
  - **Correct:** $c_t = 0.731059 + \sigma(-1)\tanh(1) = 0.731059 + 0.268941(0.761594) = \mathbf{0.935883}$ (valid positive write).
  - **Swapped (`tanh` gate, `sigma` candidate):** $c_t = 0.731059 + \tanh(-1)\sigma(1) = 0.731059 - 0.761594(0.731059) = \mathbf{0.174289}$ (a **negative** gate erases stored memory!).

**Part B — 2-Token Causal Scaled Dot-Product Attention ($d_k = 4, \sqrt{d_k} = 2$):**
$$\mathbf{Q} = \begin{bmatrix}1 & 0 & 1 & 0\\ 0 & 2 & 0 & 2\end{bmatrix},\quad \mathbf{K} = \begin{bmatrix}1 & 0 & 1 & 0\\ 0 & 1 & 0 & 1\end{bmatrix},\quad \mathbf{V} = \begin{bmatrix}1 & 0\\ 0 & 2\end{bmatrix}.$$
Scaled scores $\mathbf{S} = \mathbf{Q}\mathbf{K}^\top / 2 = \begin{bmatrix}1.0 & 0.0\\ 0.0 & 2.0\end{bmatrix}$.
- *Unmasked:* $\mathbf{A}_{\mathrm{un}} = \begin{bmatrix}0.731059 & 0.268941\\ 0.119203 & 0.880797\end{bmatrix}$ (token 1 leaks token 2!).
- *Causal mask ($S_{12} \leftarrow -\infty$):* $\mathbf{A} = \begin{bmatrix}1.000000 & 0.000000\\ 0.119203 & 0.880797\end{bmatrix}$.
- *Output:* $\mathbf{O} = \mathbf{A}\mathbf{V} = \begin{bmatrix}1.000000 & 0.000000\\ 0.119203 & 1.761594\end{bmatrix}$.

**Part C — Exact LayerNorm vs. Cell-35 Bug:**
On $\mathbf{y} = [1, 2, 3, 6]^\top$: $\mu = 3.0$, $\sigma^2 = \frac{(1-3)^2 + (2-3)^2 + (3-3)^2 + (6-3)^2}{4} = \frac{14}{4} = 3.5$, $\sigma = \sqrt{3.5} = 1.870829$.
$$\hat{\mathbf{y}} = \begin{bmatrix}-1.069045 & -0.534522 & 0.000000 & 1.603567\end{bmatrix}^\top.$$
*(Buggy formula $\frac{1}{4}\big(\sum (y_i - \mu)\big)^2 = 0^2/4 = \mathbf{0}$ identically!)*

**Part D — Decoding on Logits $\mathbf{z} = [2.0, 1.0, 0.5, -1.0]^\top$:**

| Strategy | Probabilities / Retained Set | Entropy (nats) |
|---|---|---:|
| Temperature $\tau = 0.5$ | $[0.842034,\; 0.113957,\; 0.041922,\; 0.002087]$ | $0.538139$ |
| Temperature $\tau = 1.0$ | $[0.609460,\; 0.224208,\; 0.135989,\; 0.030343]$ | $1.014403$ |
| Temperature $\tau = 2.0$ | $[0.434400,\; 0.263477,\; 0.205196,\; 0.096928]$ | $1.264817$ |
| Top-$K$ ($K=2$, $\tau=1$) | Keep $\{0,1\}$ (mass $0.833668$) $\to [0.731059,\; 0.268941]$ | — |
| Top-$P$ ($p_{\mathrm{thresh}}=0.80$, $\tau=1$) | Cumsum: $0.609460 < 0.80 \le 0.833668 \implies$ keep $\{0,1\} \to [0.731059,\; 0.268941]$ | — |

**Part E — 2-Step Beam Search ($B = 2$) Beating Greedy:**
Vocab $\{A, B, C\}$, step 1: $P(A)=0.55, P(B)=0.40, P(C)=0.05$. Step 2: $P(\cdot\mid A) = \{0.40, 0.35, 0.25\}$, $P(\cdot\mid B) = \{0.90, 0.05, 0.05\}$.
- **Greedy:** picks `A` ($0.55$) $\to$ `AA` ($P = \mathbf{0.2200}$, $\ln P = -1.514128$).
- **Beam ($B=2$):** keeps `{A, B}`, expands 6 candidates: `BA` ($0.3600, -1.021651$), `AA` ($0.2200, -1.514128$), `AB` ($0.1925, -1.647659$), `AC` ($0.1375, -1.984131$), `BC` ($0.0200, -3.912023$), `BB` ($0.0200, -3.912023$). Winner: **`BA`** ($P = \mathbf{0.3600}$, $64\%$ higher probability than greedy!).

---

## `18.4` Statistical & Neural Machine Translation: IBM 1/2/4 EM, Metrics, Attention & `QuantHaLL`

### 18.4.1 Challenges & Noisy-Channel Statistical Machine Translation (`MLMI8/1–2`)

Key linguistic challenges in MT include **domain/genre sublanguages**, **context-dependent word sense & idioms** (`pulling my leg` vs. Italian `prendendo per il naso`), **morphology** (polysynthetic, agglutinative, fusional), **word-order movement** (SVO $\leftrightarrow$ SOV $\leftrightarrow$ VSO; reordering cost grows exponentially with length), **pro-drop** (omitted subject pronouns in Spanish/Japanese), **tense & grammatical gender** disambiguation, **phonetic transliteration**, **codeswitching**, and **Quine's indeterminacy** (`"Gavagai"`).

Under the **noisy-channel (source-channel) MAP formulation** (mirroring ASR in Ch. 19), to translate an observed source sentence $\mathbf{s}$ into target sentence $\mathbf{t}$:
$$\hat{\mathbf{t}} = \arg\max_{\mathbf{t} \in \mathcal{T}} P(\mathbf{t} \mid \mathbf{s}) = \arg\max_{\mathbf{t} \in \mathcal{T}} \underbrace{P(\mathbf{s} \mid \mathbf{t})}_{\text{Translation model}} \underbrace{P(\mathbf{t})}_{\text{Language model}},$$
where $P(\mathbf{s}\mid\mathbf{t})$ is estimated from parallel corpora and $P(\mathbf{t})$ from monolingual target text.

---

### 18.4.2 Word Alignment Models & EM (`MLMI8/4`)

In the IBM alignment convention, given an English sentence $\mathbf{e}_0^I = (e_0, e_1, \dots, e_I)$ augmented with $e_0 = \text{NULL}$ (for unaligned target words), a foreign sentence $\mathbf{f}_1^J = (f_1, \dots, f_J)$, and alignment vector $\mathbf{a}_1^J \in \{0, \dots, I\}^J$ where $a_j = i \iff e_i \leftrightarrow f_j$:
$$P(\mathbf{f}_1^J, \mathbf{a}_1^J, J \mid \mathbf{e}_0^I) = \underbrace{p_L(J \mid I)}_{\text{length}} \underbrace{P_A(\mathbf{a}_1^J \mid J, I)}_{\text{alignment}} \prod_{j=1}^J \underbrace{p_T(f_j \mid e_{a_j})}_{\text{lexical translation}}.$$

1. **IBM Model 1 (uniform alignment):** $P_A(\mathbf{a}_1^J \mid J, I) = (I+1)^{-J}$. Crucially, the marginal log-likelihood $\sum_r \ln P(\mathbf{f}^{(r)} \mid \mathbf{e}^{(r)})$ is **concave** in $p_T$, so EM converges to a global maximum regardless of initialization (typically uniform flat start).
   - **E-step (exact link posterior):** Because alignments factor independently across $j$:
     $$P(a_j = i \mid \mathbf{f}_1^J, \mathbf{e}_0^I) = \frac{p_T(f_j \mid e_i)}{\sum_{i'=0}^I p_T(f_j \mid e_{i'})}.$$
   - **M-step (expected fractional counts via Lagrange multiplier $\lambda_e$ enforcing $\sum_f p_T(f\mid e) = 1$):**
     $$c(f, e) = \sum_{r=1}^R \sum_{j=1}^{J^{(r)}} \sum_{i=0}^{I^{(r)}} \mathbb{1}[f_j^{(r)} = f]\,\mathbb{1}[e_i^{(r)} = e]\,P(a_j^{(r)} = i \mid \mathbf{f}^{(r)}, \mathbf{e}^{(r)}), \qquad p_T^{\mathrm{new}}(f \mid e) = \frac{c(f, e)}{\sum_{f'} c(f', e)}.$$

2. **IBM Model 2 (positional alignment):** Replaces uniform alignment with position-dependent tables $P_A(\mathbf{a}_1^J \mid J, I) = \prod_{j=1}^J p_{M2}(a_j \mid j, J, I)$:
   $$P(a_j = i \mid \mathbf{f}_1^J, \mathbf{e}_0^I) = \frac{p_{M2}(i \mid j, J, I)\,p_T(f_j \mid e_i)}{\sum_{i'=0}^I p_{M2}(i' \mid j, J, I)\,p_T(f_j \mid e_{i'})}.$$
   Non-convex; initialized from Model 1 parameters.

3. **HMM Word Alignment Model (1st-order Markov jumps):** Models phrase cohesion via $P_A(\mathbf{a}_1^J \mid J, I) = \prod_{j=1}^J p_{\mathrm{HMM}}(a_j \mid a_{j-1}, I)$. Using Forward–Backward (Ch. 10):
   $$\alpha_j(i) = p_T(f_j \mid e_i) \sum_{i'=0}^I p_{\mathrm{HMM}}(i \mid i', I)\,\alpha_{j-1}(i'),$$
   $$\beta_j(i) = \sum_{i'=0}^I \beta_{j+1}(i')\,p_T(f_{j+1} \mid e_{i'})\,p_{\mathrm{HMM}}(i' \mid i, I),$$
   yielding link posterior $\gamma_j(i) = \dfrac{\alpha_j(i)\beta_j(i)}{\sum_{i''}\alpha_J(i'')}$ and transition posterior $\xi_j(i', i) = \dfrac{\alpha_{j-1}(i')\,p_{\mathrm{HMM}}(i\mid i', I)\,p_T(f_j\mid e_i)\,\beta_j(i)}{\sum_{i''}\alpha_J(i'')}$.

4. **IBM Model 4 (GIZA++):** Generates each sentence via (1) NULL insertion, (2) **fertility** (how many foreign words each source word produces), (3) lexical translation table filling each tablet, and (4) relative **distortion** (modeling local word-to-phrase reordering). *Limitation:* Model 4 is **deficient** (distortion can assign mass to overlapping/invalid positions, so probabilities do not sum to 1) and lacks exact polynomial DP/EM; training cascades Viterbi/hill-climbing approximations `Model 1 → Model 2 → HMM → Model 4`.

5. **Parallel EM & Document/Sentence Alignment:** Because expected counts $c(f, e)$ decompose additively across sentence pairs $r = 1, \dots, R$, EM maps directly onto MapReduce (**Mappers** run E-steps emitting fractional counts; **Reducers** normalize M-steps). Sentence/document alignment uses monotonic DP on an alignment grid (combining path-length prior + IBM-1 segment translation score) or **binary divisive clustering** (coarse-to-fine reordering-tolerant splitting).

---

### 18.4.3 Neural Machine Translation & Self-Normalized Softmax (`MLMI8/3`)

- **FFNN LM/TM & Self-Normalized Softmax:** Scoring an entire target vocabulary $|V_T|$ inside every softmax at test time is expensive. Writing $p(t \mid c) = \exp(-[t]^\top \mathbf{W}^{(K)}\mathbf{x}^{(K)}) / Z(c; \boldsymbol{\theta})$, **self-normalized training** adds a variance penalty forcing the partition function $Z(c; \boldsymbol{\theta}) \approx 1$:
  $$E_{\mathrm{SN}}(\boldsymbol{\theta}) = \sum_{p=1}^n \Big([t^p]^\top\mathbf{W}^{(K)}\mathbf{x}^{(K)} + \alpha_{\mathrm{sn}}\,[\ln Z(c^p; \boldsymbol{\theta})]^2\Big).$$
  At inference time, the raw unnormalized score approximates $\ln p(t \mid c)$ without summing over $|V_T|$.
- **Non-recurrent LSTM dropout (Zaremba et al.):** Apply dropout *only* to feed-forward vertical connections between layers (e.g., $\mathbf{W}\,\mathrm{Dropout}(\mathbf{h}_j^{(\ell-1)}) + \mathbf{U}\mathbf{h}_{j-1}^{(\ell)} + \mathbf{b}$), never to recurrent horizontal states, preserving long-term memory.
- **Seq2Seq with Attention & Ensemble Beam Search:** Combine Bahdanau/Luong global attention (§18.3.3) with width-$B$ Beam Search; ensemble $M$ NMT models by averaging step-level probabilities or log-probabilities $p_{\mathrm{ens}}(\cdot) = \frac{1}{M}\sum_{m=1}^M p_m(\cdot)$ before pruning.

---

### 18.4.4 Automatic MT Evaluation Metrics (`MLMI8/2`)

1. **BLEU** (geometric mean of clipped $n$-gram precisions, typically $N = 4$, times brevity penalty $\mathrm{BP}$):
   $$\mathrm{BLEU}(T, R) = \mathrm{BP}(c, r) \cdot \exp\!\left(\frac{1}{N}\sum_{n=1}^N \ln p_n(T, R)\right),$$
   $$p_n(T, R) = \frac{\sum_i \bar{c}_n^{\,i}}{\sum_i c_n^{\,i}}, \qquad \mathrm{BP}(c, r) = \begin{cases} 1 & c > r, \\ \exp\!\left(1 - \dfrac{r}{c}\right) & c \le r, \end{cases}$$
   where $\bar{c}_n^{\,i}$ counts hypothesized $n$-grams **clipped** to the maximum count occurring in any single reference sentence, $c = \sum_i |T^i|$ is total hypothesis length, and $r$ is effective reference length (e.g., closest reference length, or shortest in `MLMI8/2`).
   - *Erratum fixed (`E-P0-13`, `MLMI8/2` L62):* The source notebook writes `\log p_n(T,R) = \frac{\sum_i \bar{c}_n^i}{\sum_i c_n^i}` on the LHS! The ratio is the **unlogged** precision $p_n(T, R)$, which is then logged inside $\exp(\frac{1}{N}\sum_n \ln p_n)$.
2. **WER & TER:** Word Error Rate $\mathrm{WER} = (\mathrm{Ins} + \mathrm{Del} + \mathrm{Sub}) / N_{\mathrm{ref}}$; Translation Edit Rate adds block shifts: $\mathrm{TER} = (\mathrm{Ins} + \mathrm{Del} + \mathrm{Sub} + \mathrm{Shft}) / N_{\mathrm{ref}}$.
3. **METEOR:** Aligns unigrams allowing stems and synonyms, computes recall-weighted harmonic mean $F_{\mathrm{mean}} = \dfrac{10 P R}{R + 9 P}$, and penalizes fragmented alignments across $n_{\mathrm{ch}}$ contiguous chunks out of $m_{\mathrm{match}}$ matched unigrams via $\mathrm{pen} = 0.5\,(n_{\mathrm{ch}}/m_{\mathrm{match}})^3$: $\mathrm{METEOR} = F_{\mathrm{mean}}(1 - \mathrm{pen})$.
4. **NIST, ROUGE & HyTER:** NIST weights rare matching $n$-grams by information gain; ROUGE measures recall-oriented overlap (summarization); **HyTER** represents exponentially many meaning-equivalent human references (median $>10^8$ per sentence) as a compact **Finite-State Automaton (FSA)** and computes exact minimum string edit distance.

---

### 18.4.5 Low-Resource MT Hallucination Evaluation (`comp0087/week2-mt.pdf` — `QuantHaLL`)

Whereas classical lexical metrics (`BLEU`/`TER`) penalize valid paraphrases and can fail to distinguish mild mistranslation from fluent **hallucination**, **`QuantHaLL`** (*Quantifying Hallucination in Machine Translation for Low-Resource Languages*, `comp0087/week2-mt.pdf` — *grounded strictly in the verified inventory extraction record `inventories/cluster2_ucl_cl.md` §10.5; see Appendix A*) frames hallucination detection as a binary classification and evaluation pipeline combining:
- **Cross-lingual embedding cosine similarity** between source and hypothesis representations,
- **Cross-validation** and **confusion-matrix binary classification metrics** (precision, recall, F1) to quantify detector reliability, and
- **Benchmarks against modern LLMs** (including Command-R) on low-resource translation pairs.

*(Note: `comp0087/lecture-notes-official/week1-nlp-basics.pdf` is a 47-page rasterized slide deck with 0 extractable characters and remains tagged `[UNVERIFIED / SKIPPED]` per `E-P1-13`.)*

---

### Worked Example 18.4 — IBM Model 1 EM (2 Iterations) & Clipped BLEU-2

**Part A — IBM Model 1 EM with `NULL` Token:**
Parallel corpus ($R = 2$):
- Pair 1: $\mathbf{e}^{(1)} = (\text{NULL}, \text{the}, \text{cat})$, $\mathbf{f}^{(1)} = (\text{le}, \text{chat})$
- Pair 2: $\mathbf{e}^{(2)} = (\text{NULL}, \text{the}, \text{dog})$, $\mathbf{f}^{(2)} = (\text{le}, \text{chien})$

Foreign vocab $|V_f| = 3$ (`chat, chien, le`). Uniform initialization: $t^{(0)}(f \mid e) = 1/3$ for all $(f, e)$.

- **Iteration 1 (E-step):** Every sentence has $I + 1 = 3$ English tokens with equal $t^{(0)}$, so every link posterior is $1/3$.
  - Fractional counts: $c(\text{le}, \text{NULL}) = c(\text{le}, \text{the}) = 2/3$; $c(\text{chat}, \text{NULL}) = c(\text{chat}, \text{the}) = c(\text{chien}, \text{NULL}) = c(\text{chien}, \text{the}) = 1/3$. For `cat`: $c(\text{le}, \text{cat}) = c(\text{chat}, \text{cat}) = 1/3$, $c(\text{chien}, \text{cat}) = 0$.
- **Iteration 1 (M-step):**
  - $t^{(1)}(f \mid \text{NULL}) = t^{(1)}(f \mid \text{the}) = \{\text{le}: \mathbf{0.5000},\; \text{chat}: 0.2500,\; \text{chien}: 0.2500\}$.
  - $t^{(1)}(f \mid \text{cat}) = \{\text{le}: 0.5000,\; \text{chat}: \mathbf{0.5000},\; \text{chien}: 0.0000\}$.
  - $t^{(1)}(f \mid \text{dog}) = \{\text{le}: 0.5000,\; \text{chat}: 0.0000,\; \text{chien}: \mathbf{0.5000}\}$.
- **Iteration 2 (M-step after updated posteriors):**
  - $t^{(2)}(f \mid \text{NULL}) = t^{(2)}(f \mid \text{the}) = \{\text{le}: \mathbf{0.571429},\; \text{chat}: 0.214286,\; \text{chien}: 0.214286\}$.
  - $t^{(2)}(f \mid \text{cat}) = \{\text{le}: 0.400000,\; \text{chat}: \mathbf{0.600000},\; \text{chien}: 0.000000\}$.
  - $t^{(2)}(f \mid \text{dog}) = \{\text{le}: 0.400000,\; \text{chat}: 0.000000,\; \text{chien}: \mathbf{0.600000}\}$.
  Notice how `cat -> chat` and `dog -> chien` sharpen immediately while `le` concentrates on `NULL`/`the`.

**Part B — Clipped BLEU-2 with Brevity Penalty:**
- Reference: `["the", "cat", "is", "on", "the", "mat"]` ($r = 6$).
- Hypothesis: `["the", "the", "the", "cat"]` ($c = 4$).

1. **Unigrams ($n=1$, 4 hypothesis unigrams):** `"the"` appears 3 times in hyp but only **2** times in ref (clipped to $2$); `"cat"` appears 1 time (clipped to $1$). Thus $p_1 = (2 + 1)/4 = \mathbf{0.750000}$.
2. **Bigrams ($n=2$, 3 hypothesis bigrams):** `("the","the")` $\to 0$, `("the","the")` $\to 0$, `("the","cat")` $\to 1$. Thus $p_2 = 1/3 = \mathbf{0.333333}$.
3. **Brevity penalty:** Since $c = 4 \le r = 6$, $\mathrm{BP} = \exp(1 - 6/4) = \exp(-0.5) = \mathbf{0.606531}$.
4. **BLEU-2:** $\mathrm{BP}\cdot\sqrt{p_1 p_2} = 0.606531 \cdot \sqrt{0.75 \cdot 0.333333} = 0.606531 \cdot 0.5 = \mathbf{0.303265}$.

*(Without clipping, $p_1$ would falsely hit $4/4 = 1.00$!)*

---

## Companion Lab `L24` — IR Search Engine (BM25 + Dirichlet QL) & MLMI13 Sentiment Practical

> **Sources:** `UCL-MSc-DSML/COMP0084/Coursework 1/task{1..4}.py`, `MLMI13/*`.
> **Stack:** Python 3.12 (`numpy`, `pandas`, `nltk`, `scikit-learn`, `gensim`, `scipy.special`, `decimal`).
> **Runtime Tag:** **`[RUNTIME UNVERIFIED — offline VM]`** for third-party libraries (`nltk`, `sklearn`, `gensim`, `pandas`, `numpy`, `scipy`). All pure-Python IR/NB/SignTest logic in Milestones 1–3 is verified directly via Python 3.12 stdlib in `/tmp/m18_verify/`.
> **Fixes Enforced:** `E-P0-23`, `E-P0-32`, `E-P2-14`.

### Milestone Guide

| Milestone | Objective | Expected Data Structures / Outputs | Hints & Bug Fixes |
|---|---|---|---|
| **M1** | Regex tokenizer, Zipf fit & positional inverted index | `tokens: list[str]`, `inv_idx: dict[str, dict[int, list[int]]]` | Use `re.findall`, `set` vocab (`O(1)`), and single-pass `enumerate` (`E-P0-32`). |
| **M2** | TF-IDF cosine VSM, unique-term BM25 & OOV-safe Laplace/Lidstone/Dirichlet QL | Sorted `list[tuple[int, float]]` top-$K$ rankings per query | Iterate `Counter(query).items()` in BM25; pass `p_inverted_index` & `candidate_passages` explicitly; skip or floor zero-background OOV terms in Dirichlet (`E-P0-32`). |
| **M3** | `MLMI13` Q0–Q8: `Lexicon`, smoothed `NaiveBayesText`, 10-fold CV `Evaluation`, stemming, fixed `SVMText` (`bigrams`/`trigrams`/POS), `SVMDoc2Vec`, exact `SignTest` | `acc: float in [0,1]`, `std: float`, `p_value: Decimal in [0,1]` | Fix `[polarity, magnitude]` order (`E-P0-23`), append `bigram`/`trigram` with empty guard (`E-P0-23`), exact fold-boundary std (`E-P2-14`), clamp `SignTest` `p <= 1`. |

### Starter Implementation (Milestones 1–2: Clean Stdlib IR Engine)

```python
import math
import re
from collections import Counter


TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def tokenize(text: str, stop_words: set[str] | None = None) -> list[str]:
    """Regex tokenizer preserving punctuated words and contractions (fixes task1.py)."""
    tokens = TOKEN_RE.findall(text.lower())
    if stop_words:
        tokens = [t for t in tokens if t not in stop_words]
    return tokens


def zipf_distribution(vocab_size: int, s: float = 1.0) -> list[float]:
    """Exact Zipf PMF F(k; s, |V|) over ranks k = 1..vocab_size."""
    weights = [k ** (-s) for k in range(1, vocab_size + 1)]
    norm = sum(weights)
    return [w / norm for w in weights]


def build_positional_index(
    pid_to_tokens: dict[int, list[str]],
    vocab: set[str] | None = None,
) -> dict[str, dict[int, list[int]]]:
    """Single-pass O(C) positional inverted index (fixes task2.py O(|V|) & .index() bugs)."""
    inv_index: dict[str, dict[int, list[int]]] = {}
    for pid, tokens in pid_to_tokens.items():
        for pos, term in enumerate(tokens):
            if vocab is not None and term not in vocab:
                continue
            inv_index.setdefault(term, {}).setdefault(pid, []).append(pos)
    return inv_index


def score_bm25(
    query_tokens: list[str],
    pid: int,
    pid_to_tokens: dict[int, list[str]],
    p_inv_index: dict[str, dict[int, list[int]]],
    avdl: float,
    k1: float = 1.2,
    k2: float = 100.0,
    b: float = 0.75,
    non_negative_idf: bool = True,
) -> float:
    """Fixed Okapi BM25: iterates unique query terms and avoids globals (fixes task3.py)."""
    N = len(pid_to_tokens)
    dl = len(pid_to_tokens[pid])
    K_d = k1 * ((1.0 - b) + b * (dl / avdl))
    q_counts = Counter(query_tokens)
    score = 0.0
    for term, qfi in q_counts.items():
        postings = p_inv_index.get(term)
        if not postings:
            continue
        ni = len(postings)
        fi = len(postings.get(pid, ()))
        ratio = (N - ni + 0.5) / (ni + 0.5)
        idf = math.log(1.0 + ratio) if non_negative_idf else math.log(ratio)
        tf_doc = ((k1 + 1.0) * fi) / (K_d + fi)
        tf_qry = ((k2 + 1.0) * qfi) / (k2 + qfi)
        score += idf * tf_doc * tf_qry
    return score


def score_query_likelihood(
    query_tokens: list[str],
    pid: int,
    pid_to_tokens: dict[int, list[str]],
    p_inv_index: dict[str, dict[int, list[int]]],
    total_tokens: int,
    model: str = "dirichlet",
    epsilon: float = 0.1,
    mu: float = 50.0,
    oov_floor: float | None = None,
) -> float:
    """OOV-safe Laplace, Lidstone, and Dirichlet Query Likelihood (fixes task4.py -inf bug)."""
    dl = len(pid_to_tokens[pid])
    vocab_size = len(p_inv_index)
    ll = 0.0
    for term, qfi in Counter(query_tokens).items():
        postings = p_inv_index.get(term)
        m = len(postings.get(pid, ())) if postings else 0
        if model == "laplace":
            p = (m + 1.0) / (dl + vocab_size)
        elif model == "lidstone":
            p = (m + epsilon) / (dl + vocab_size * epsilon)
        elif model == "dirichlet":
            cqi = sum(len(pos_list) for pos_list in postings.values()) if postings else 0
            p_col = cqi / total_tokens if total_tokens > 0 else 0.0
            if m == 0 and p_col == 0.0:
                if oov_floor is None:
                    continue  # rank-invariant skip for collection-OOV terms
                p = oov_floor
            else:
                p = (m + mu * p_col) / (dl + mu)
        else:
            raise ValueError(f"Unknown smoothing model: {model!r}")
        ll += qfi * math.log(p)
    return ll
```

### Milestone 3 Starter (`MLMI13` Fixed Lexicon, NB, `SVMText`, `Evaluation`, `SignTest`)

```python
import math
from collections import Counter
from decimal import Decimal, getcontext
from typing import NamedTuple


class LexiconEntry(NamedTuple):
    polarity: str   # "positive", "negative", "neutral", "both"
    magnitude: str  # "weaksubj", "strongsubj"


class FixedEvaluation:
    """Base CV evaluator with exact fold-boundary std (fixes Analysis.py 11-iter bug)."""

    def __init__(self) -> None:
        self.predictions: list[str] = []
        self.fold_accuracies: list[float] = []

    def get_accuracy(self) -> float:
        return self.predictions.count("+") / len(self.predictions) if self.predictions else 0.0

    def get_std_deviation(self) -> float:
        if not self.fold_accuracies:
            # Fallback splits into exact 10 contiguous chunks with no 11th remainder chunk
            n = len(self.predictions)
            k = 10
            q, r = divmod(n, k)
            accs = []
            start = 0
            for f in range(k):
                end = start + q + (1 if f < r else 0)
                chunk = self.predictions[start:end]
                accs.append(chunk.count("+") / len(chunk) if chunk else 0.0)
                start = end
        else:
            accs = self.fold_accuracies
        mean_acc = sum(accs) / len(accs)
        return math.sqrt(sum((a - mean_acc) ** 2 for a in accs) / len(accs))


def extract_review_tokens(
    review: list,
    bigrams: bool = False,
    trigrams: bool = False,
    discard_closed_class: bool = False,
) -> list:
    """Fixed token extractor for NaiveBayesText & SVMText (fixes E-P0-23 append(term) bug)."""
    if not review:
        return []
    open_prefixes = ("NN", "JJ", "RB", "VB")
    out: list = []
    for item in review:
        if isinstance(item, tuple) and len(item) == 2 and discard_closed_class:
            if item[1][:2] in open_prefixes:
                out.append(item)
        else:
            out.append(item)
    if bigrams and len(review) >= 2:
        for i in range(len(review) - 1):
            out.append((review[i], review[i + 1]))
    if trigrams and len(review) >= 3:
        for i in range(len(review) - 2):
            out.append((review[i], review[i + 1], review[i + 2]))
    return out


class FixedNaiveBayesText(FixedEvaluation):
    """Log-space Multinomial NB with optional Laplace (add-1) smoothing."""

    def __init__(self, smoothing: bool = True, bigrams: bool = False,
                 trigrams: bool = False, discard_closed_class: bool = False) -> None:
        super().__init__()
        self.smoothing = smoothing
        self.bigrams = bigrams
        self.trigrams = trigrams
        self.discard_closed_class = discard_closed_class
        self.vocab: set = set()
        self.log_prior: dict[str, float] = {}
        self.log_cond: dict[str, dict] = {}
        self.default_log_prob: dict[str, float] = {}

    def train(self, reviews: list[tuple[str, list]]) -> None:
        self.vocab = set()
        class_docs: Counter[str] = Counter()
        class_counts: dict[str, Counter] = {}
        for label, rev in reviews:
            class_docs[label] += 1
            toks = extract_review_tokens(
                rev, self.bigrams, self.trigrams, self.discard_closed_class
            )
            self.vocab.update(toks)
            class_counts.setdefault(label, Counter()).update(toks)
        total_docs = sum(class_docs.values())
        v_size = len(self.vocab)
        self.log_prior = {c: math.log(cnt / total_docs) for c, cnt in class_docs.items()}
        self.log_cond = {}
        self.default_log_prob = {}
        for c, counts in class_counts.items():
            total_tok = sum(counts.values())
            if self.smoothing:
                denom = total_tok + v_size
                self.log_cond[c] = {w: math.log((counts[w] + 1) / denom) for w in self.vocab}
                self.default_log_prob[c] = math.log(1.0 / denom)
            else:
                self.log_cond[c] = {
                    w: (math.log(counts[w] / total_tok) if counts[w] > 0 else float("-inf"))
                    for w in self.vocab
                }
                self.default_log_prob[c] = float("-inf")

    def predict_one(self, review: list) -> str:
        toks = extract_review_tokens(
            review, self.bigrams, self.trigrams, self.discard_closed_class
        )
        scores = {}
        for c in self.log_prior:
            s = self.log_prior[c]
            cond = self.log_cond[c]
            for w in toks:
                if w in self.vocab:
                    s += cond[w]
            scores[c] = s
        return max(sorted(scores), key=lambda c: scores[c])


def exact_sign_test(results_1: list[str], results_2: list[str]) -> Decimal:
    """Exact two-tailed binomial Sign Test with ceiling tie-splitting (clamped <= 1)."""
    if len(results_1) != len(results_2):
        raise ValueError("Paired prediction lists must have equal length.")
    getcontext().prec = 50
    ties = plus = minus = 0
    for a, b in zip(results_1, results_2):
        if a == b:
            ties += 1
        elif a == "-" and b == "+":
            plus += 1
        elif a == "+" and b == "-":
            minus += 1
    half_ties = math.ceil(ties / 2)
    n = 2 * half_ties + plus + minus
    k = half_ties + min(plus, minus)
    tail = sum((Decimal(math.comb(n, i)) for i in range(k + 1)), Decimal(0))
    p_val = Decimal(2) * tail * (Decimal("0.5") ** Decimal(n))
    return min(Decimal(1), p_val)
```

### Verification & `SOLUTIONS` Check (`L24`)
*(Pure Python 3 stdlib check — runnable offline!)*

```python
def verify_l24() -> None:
    corpus = {
        1: tokenize("Cat sat, mat! Cat."),
        2: tokenize("Cat dog bird."),
        3: tokenize("Dog bark; loud park mat."),
    }
    assert corpus[1] == ["cat", "sat", "mat", "cat"]
    idx = build_positional_index(corpus)
    assert idx["cat"][1] == [0, 3]
    avdl = sum(len(v) for v in corpus.values()) / len(corpus)
    s_d1 = score_bm25(["cat", "cat", "dog"], 1, corpus, idx, avdl, non_negative_idf=True)
    s_d2 = score_bm25(["cat", "cat", "dog"], 2, corpus, idx, avdl, non_negative_idf=True)
    assert s_d2 > s_d1, "Doc matching both unique query terms should outrank repeat-only doc"

    total_tok = sum(len(v) for v in corpus.values())
    ql_d1 = score_query_likelihood(["cat", "quantum"], 1, corpus, idx, total_tok, model="dirichlet")
    ql_d2 = score_query_likelihood(["cat", "quantum"], 2, corpus, idx, total_tok, model="dirichlet")
    assert math.isfinite(ql_d1) and math.isfinite(ql_d2) and ql_d1 > ql_d2

    # Verify E-P0-23 bigram/trigram extraction & empty review guard
    assert extract_review_tokens([], bigrams=True, trigrams=True) == []
    toks = extract_review_tokens(["not", "good", "at", "all"], bigrams=True, trigrams=True)
    assert ("not", "good") in toks and ("not", "good", "at") in toks
    assert toks.count("all") == 1, "Must not repeat final unigram for n-grams"

    # Verify exact Sign Test matches Worked Example 18.2 & clamping <= 1
    r1 = ["+"] * 6 + ["-"] * 12 + ["+"] * 2
    r2 = ["+"] * 6 + ["+"] * 12 + ["-"] * 2
    p = exact_sign_test(r1, r2)
    assert abs(float(p) - 0.04138947) < 1e-6
    assert exact_sign_test(["+"] * 4 + ["-"] * 3 + ["+"] * 3, ["+"] * 4 + ["+"] * 3 + ["-"] * 3) == Decimal(1)

    # Verify FixedEvaluation std has 10 folds even when N % 10 != 0
    ev = FixedEvaluation()
    ev.predictions = ["+"] * 103
    assert ev.get_std_deviation() == 0.0
```

*Extension hint (`Q8` `SVMDoc2Vec`, `[RUNTIME UNVERIFIED — offline VM]`):* For `gensim.models.Doc2Vec`, use `vector = model.infer_vector(tokens)`, rescale via `2 * (v - v.min()) / (v.max() - v.min()) - 1` (with zero-range guard returning `np.zeros_like(v)`), and pass to `sklearn.svm.LinearSVC()` or `SVC()`.

---

## Companion Lab `L25` — Stacked Transformer, Causal GPT & Postcode OCR VLM

> **Sources:** `dl_for_computer_vision/{lecture_notes_2.ipynb, rnn.py, transformers_model.py}`.
> **Stack:** Python 3.12 (`torch >= 2.0`, `numpy`, `matplotlib`).
> **Runtime Tag:** **`[RUNTIME UNVERIFIED — offline VM]`** (`torch` not installed on offline VM; all code blocks syntax-verified with `ast.parse` and `py_compile`, and math double-checked in pure Python).
> **Fixes Enforced:** `E-P0-21`, `E-P0-22`, `E-P1-06`, `E-P2-04`.

### Milestone Guide & Tensor Shape Trace

| Milestone | Objective | Expected Tensor Shapes `(batch-first)` | Fixes Applied |
|---|---|---|---|
| **M1** | From-scratch `LSTMCell` & `LSTM` (missing upstream in `rnn.py`) | `x: (B, L, D_in)` $\to$ `h_seq: (B, L, D_h)`, `(h_T, c_T): (B, D_h)` | `i_t = sigmoid`, `c_tilde = tanh` (`E-P0-22`) |
| **M2** | Fixed 6-layer **sequentially stacked** `Transformer` + `GridPosition` + `MHSA` | `x: (B, L_src, D_in)`, `y: (B, L_tgt, D_out)` $\to$ `logits: (B, L_tgt, D_out)` | `input_tokens = enc(input_tokens)` (`E-P0-21`), unpack `_, b_values`, `forward()` + `torch.no_grad()` (`E-P1-06`) |
| **M3** | Causal Decoder-Only GPT decoding: Temperature, Top-$K$, Top-$P$ & Beam Search | `logits: (B, |V|)` $\to$ sampled token `(B,)` / beam `list[int]` | `SupervisionKind` enum ints (no trailing commas), `float('-inf')` causal mask |
| **M4** | Fixed Postcode OCR VLM training & accuracy metric | `y_input: (B, 9, |V|)`, `t: (B, 9)` $\to$ single slice `[:, :-1]` `(B, 8)` | Remove double `[:, :-1]` slice (`E-P0-21`), prepend `start_token` in salience slider |

### Reference PyTorch 2.x Implementation (`L25`)

```python
from enum import IntEnum
import math
from typing import Callable, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Milestone 1: From-scratch LSTM (missing upstream in dl_for_cv/rnn.py) ---

class ManualLSTMCell(nn.Module):
    """Explicit LSTM cell with correct sigmoid gates and tanh candidate (fixes E-P0-22)."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        # Fused linear projections for [f, i, c_tilde, o]
        self.proj = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def forward(
        self, x_t: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_prev, c_prev = state  # each (B, H)
        z = torch.cat([x_t, h_prev], dim=-1)  # (B, D_in + H)
        z_f, z_i, z_c, z_o = torch.chunk(self.proj(z), 4, dim=-1)
        f_t = torch.sigmoid(z_f)
        i_t = torch.sigmoid(z_i)      # gate MUST be sigmoid, NOT tanh!
        c_tilde = torch.tanh(z_c)     # candidate MUST be tanh, NOT sigmoid!
        o_t = torch.sigmoid(z_o)
        c_t = f_t * c_prev + i_t * c_tilde
        h_t = o_t * torch.tanh(c_t)
        return h_t, c_t


class ManualLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.cell = ManualLSTMCell(input_size, hidden_size)
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        # x: (B, L, D_in)
        bsz, seq_len, _ = x.shape
        h = x.new_zeros(bsz, self.hidden_size)
        c = x.new_zeros(bsz, self.hidden_size)
        outputs = []
        for t in range(seq_len):
            h, c = self.cell(x[:, t], (h, c))
            outputs.append(h)
        return torch.stack(outputs, dim=1), (h, c)  # (B, L, H), ((B, H), (B, H))


# --- Milestone 2: Fixed Stacked Transformer & GridPosition ---

class SupervisionKind(IntEnum):
    """Fixed enum without trailing-comma tuple bug (fixes E-P0-21)."""
    Supervised = 0
    Unsupervised = 1
    SemiSupervised = 2


class FixedGridPosition(nn.Module):
    """Unpacks (a_values, b_values) tuple cleanly and stores buffer (fixes E-P0-21)."""

    def __init__(self, rows: int, cols: int, hidden_size: int, max_log_scale: float | None = None) -> None:
        super().__init__()
        if hidden_size % 4 != 0:
            raise ValueError("hidden_size must be divisible by 4 for 2D cos/sin encodings.")
        self.rows = rows
        self.cols = cols
        if max_log_scale is None:
            max_log_scale = max(0.0, math.log2(max(rows, cols) / (2.0 * math.pi)))
        n_freq = hidden_size // 4
        freqs = 2.0 ** torch.linspace(0.0, max_log_scale, n_freq)  # (n_freq,)
        b_vals = (torch.eye(2).unsqueeze(0) * freqs.view(-1, 1, 1)).reshape(-1, 2).T  # (2, 2*n_freq)
        self.register_buffer("b_values", b_vals)

    def forward(self, length: int) -> torch.Tensor:
        idx = torch.arange(length, device=self.b_values.device)
        r = (idx // self.cols).float() / max(self.rows, 1)
        c = (idx % self.cols).float() / max(self.cols, 1)
        uv = 2.0 * torch.stack([r, c], dim=-1)  # (L, 2)
        enc = (math.pi * uv) @ self.b_values    # (L, hidden_size // 2)
        return torch.cat([enc.cos(), enc.sin()], dim=-1)  # (L, hidden_size)


class MultiHeadAttention(nn.Module):
    def __init__(self, token_size: int, num_heads: int) -> None:
        super().__init__()
        if token_size % num_heads != 0:
            raise ValueError(f"{token_size} must be divisible by {num_heads}")
        self.num_heads = num_heads
        self.head_size = token_size // num_heads
        self.q_proj = nn.Linear(token_size, token_size)
        self.k_proj = nn.Linear(token_size, token_size)
        self.v_proj = nn.Linear(token_size, token_size)
        self.o_proj = nn.Linear(token_size, token_size)

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        causal_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, l_q, dim = q_in.shape
        l_k = k_in.size(1)
        q = self.q_proj(q_in).view(bsz, l_q, self.num_heads, self.head_size).transpose(1, 2)
        k = self.k_proj(k_in).view(bsz, l_k, self.num_heads, self.head_size).transpose(1, 2)
        v = self.v_proj(v_in).view(bsz, l_k, self.num_heads, self.head_size).transpose(1, 2)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_size)  # (B, H, L_q, L_k)
        if causal_mask is not None:
            logits = logits.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(logits, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(bsz, l_q, dim)
        return self.o_proj(out), attn


class TransformerEncoderBlock(nn.Module):
    def __init__(self, token_size: int, num_heads: int, mlp_ratio: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.mhsa = MultiHeadAttention(token_size, num_heads)
        self.norm1 = nn.LayerNorm(token_size)
        self.norm2 = nn.LayerNorm(token_size)
        self.ffn = nn.Sequential(
            nn.Linear(token_size, mlp_ratio * token_size),
            nn.GELU(),
            nn.Linear(mlp_ratio * token_size, token_size),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.mhsa(x, x, x, causal_mask=None)
        x = self.norm1(x + self.drop(attn_out))
        return self.norm2(x + self.drop(self.ffn(x)))


class TransformerDecoderBlock(nn.Module):
    def __init__(self, token_size: int, num_heads: int, max_len: int,
                 mlp_ratio: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(token_size, num_heads)
        self.cross_attn = MultiHeadAttention(token_size, num_heads)
        self.norm1 = nn.LayerNorm(token_size)
        self.norm2 = nn.LayerNorm(token_size)
        self.norm3 = nn.LayerNorm(token_size)
        self.ffn = nn.Sequential(
            nn.Linear(token_size, mlp_ratio * token_size),
            nn.GELU(),
            nn.Linear(mlp_ratio * token_size, token_size),
        )
        self.drop = nn.Dropout(dropout)
        mask = torch.triu(torch.ones(1, 1, max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask)

    def forward(self, y: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        l_y = y.size(1)
        sa, _ = self.self_attn(y, y, y, causal_mask=self.causal_mask[:, :, :l_y, :l_y])
        y = self.norm1(y + self.drop(sa))
        ca, _ = self.cross_attn(y, memory, memory, causal_mask=None)
        y = self.norm2(y + self.drop(ca))
        return self.norm3(y + self.drop(self.ffn(y)))


class FixedStackedTransformer(nn.Module):
    """Properly stacked encoder -> final memory -> stacked decoder (fixes E-P0-21)."""

    def __init__(self, max_in: int, in_size: int, token_size: int,
                 max_out: int, out_size: int, num_blocks: int, num_heads: int,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.out_size = out_size
        self.in_proj = nn.Linear(in_size, token_size)
        self.out_proj = nn.Linear(out_size, token_size)
        self.in_pos = nn.Parameter(torch.randn(1, max_in, token_size) * 0.02)
        self.out_pos = nn.Parameter(torch.randn(1, max_out + 1, token_size) * 0.02)
        self.encoders = nn.ModuleList(
            [TransformerEncoderBlock(token_size, num_heads, dropout=dropout) for _ in range(num_blocks)]
        )
        self.decoders = nn.ModuleList(
            [TransformerDecoderBlock(token_size, num_heads, max_out + 1, dropout=dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Linear(token_size, out_size)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        enc = self.in_proj(x) + self.in_pos[:, : x.size(1)]
        for block in self.encoders:
            enc = block(enc)  # REASSIGNED sequentially across all num_blocks layers!
        dec = self.out_proj(y) + self.out_pos[:, : y.size(1)]
        for block in self.decoders:
            dec = block(dec, enc)
        return self.head(dec)  # (B, L_tgt, out_size)


# --- Milestone 3: Sampling (Temperature / Top-K / Top-P) & Beam Search ---

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """logits: (B, |V|) -> sampled token indices (B,)."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    scaled = logits / temperature
    if top_k is not None and 0 < top_k < scaled.size(-1):
        thresh = torch.topk(scaled, top_k, dim=-1).values[:, -1:].contiguous()
        scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        # Keep the first token that pushes cumulative prob >= top_p
        drop = (cum_probs - probs) >= top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(-1, sorted_idx, sorted_logits)
    return torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1).squeeze(-1)


class BeamItem(NamedTuple):
    log_prob: float
    tokens: list[int]


def beam_search_decode(
    x_single: torch.Tensor,
    net: FixedStackedTransformer,
    start_token: int,
    max_len: int,
    end_token: int | None = None,
    num_beams: int = 4,
) -> list[int]:
    """Autoregressive Beam Search returning best token sequence (excluding start_token)."""
    net.eval()
    beams = [BeamItem(0.0, [start_token])]
    for step in range(max_len):
        active_x = x_single.unsqueeze(0).expand(len(beams), -1, -1)
        y_tok = torch.tensor([b.tokens for b in beams], dtype=torch.long, device=x_single.device)
        y_oh = F.one_hot(y_tok, net.out_size).float()
        with torch.no_grad():
            logits = net(active_x, y_oh)[:, step]  # (num_active, |V|)
        log_probs = F.log_softmax(logits, dim=-1)
        frontier: list[BeamItem] = []
        for b_idx, beam in enumerate(beams):
            if end_token is not None and beam.tokens[-1] == end_token:
                frontier.append(beam)
                continue
            vals, idxs = torch.topk(log_probs[b_idx], k=min(num_beams, net.out_size))
            for lp, tok in zip(vals.tolist(), idxs.tolist()):
                frontier.append(BeamItem(beam.log_prob + lp, beam.tokens + [tok]))
        frontier.sort(key=lambda item: item.log_prob, reverse=True)
        beams = frontier[:num_beams]
    return beams[0].tokens[1:]


# --- Milestone 4: Fixed Single-Slice Postcode Loss & Accuracy ---

def compute_postcode_loss_and_accuracy(
    net: FixedStackedTransformer,
    x: torch.Tensor,
    y: torch.Tensor,
    start_token: int,
    end_token: int,
    criterion: nn.Module,
) -> tuple[torch.Tensor, float]:
    """Single-slice [:, :-1] so max accuracy is 100%, NOT 87.5% (fixes E-P0-21)."""
    bsz, length = y.shape
    y_start = torch.full((bsz, 1), start_token, dtype=torch.long, device=y.device)
    y_end = torch.full((bsz, 1), end_token, dtype=torch.long, device=y.device)
    y_in = F.one_hot(torch.cat([y_start, y], dim=1), net.out_size).float()  # (B, L+1, |V|)
    targets = torch.cat([y, y_end], dim=1)                                  # (B, L+1)

    logits = net(x, y_in)                                                   # (B, L+1, |V|)
    loss = criterion(logits.reshape(-1, net.out_size), targets.reshape(-1))

    # SINGLE slice removes only <eos>; all L postcode positions are scored!
    preds = logits[:, :-1].argmax(dim=-1)                                   # (B, L)
    token_acc = (preds == targets[:, :-1]).float().mean().item()
    return loss, token_acc
```

### Verification & `SOLUTIONS` Check (`L25`)
*(Requires PyTorch 2.x — **`[RUNTIME UNVERIFIED — offline VM]`**; syntax-checked with `ast.parse` and `py_compile`.)*

```python
def verify_l25() -> None:
    torch.manual_seed(0)
    # M1: ManualLSTM shape & finite gradient check
    lstm = ManualLSTM(input_size=16, hidden_size=32)
    x_seq = torch.randn(4, 10, 16)
    h_seq, (h_T, c_T) = lstm(x_seq)
    assert h_seq.shape == (4, 10, 32) and h_T.shape == (4, 32) and c_T.shape == (4, 32)

    # M2: Verify FixedGridPosition returns tensor (not tuple!) and FixedStackedTransformer stacks
    pe = FixedGridPosition(rows=7, cols=56, hidden_size=32)
    assert pe(7 * 56).shape == (392, 32)
    net = FixedStackedTransformer(max_in=12, in_size=16, token_size=32,
                                  max_out=8, out_size=40, num_blocks=6, num_heads=4)
    # Mutating layer 0 weights MUST affect encoder output fed to decoder (proves sequential stacking)
    x_img = torch.randn(2, 12, 16)
    y_tok = torch.randint(0, 38, (2, 8))
    loss, acc = compute_postcode_loss_and_accuracy(
        net, x_img, y_tok, start_token=38, end_token=39, criterion=nn.CrossEntropyLoss()
    )
    loss.backward()
    assert net.encoders[0].mhsa.q_proj.weight.grad.abs().sum().item() > 0.0
    assert 0.0 <= acc <= 1.0

    # Verify single-slice accuracy reaches EXACTLY 1.0 (100%, not capped at 87.5%)
    dummy_logits = F.one_hot(torch.cat([y_tok, torch.full((2, 1), 39)], dim=1), 40).float() * 10.0
    assert (dummy_logits[:, :-1].argmax(dim=-1) == y_tok).float().mean().item() == 1.0
    # Whereas the buggy double-slice drops 1 of 8 chars -> 7/8 = 0.875 max!
    assert (dummy_logits[:, :-1][:, :-1].argmax(dim=-1) == y_tok[:, :-1]).float().sum().item() / (2 * 8) == 0.875
```

*(Note for `postcodes_slider_data` fix `E-P0-21`: always prepend `dataset.start_token` to `y_prefix`: `y_prefix = torch.tensor([dataset.start_token] + [dataset.output_tokens.index(c) for c in predicted[:pos]])` so position `pos` predicts character `predicted[pos]` identically to training!)*

---

## `18.Q` End-of-Chapter Exercises & Worked Solutions

> **Watch Out! — High-Frequency Exam & Implementation Pitfalls**
> 1. **BM25 double-counting (`task3.py`):** Never write `for term in query:` while also multiplying by `qf_i`. Always sum over `Counter(query).items()` — and watch for negative $\mathrm{IDF}_{\mathrm{RSJ}}$ when $n_w > N/2$.
> 2. **Dirichlet OOV collapse (`task4.py`):** An OOV query word gives `num/dom == 0` under Dirichlet smoothing; never `break` with `-inf` or every document ties randomly.
> 3. **Swapped LSTM gates (`nb2` C22):** Gates ($\mathbf{f}_t, \mathbf{i}_t, \mathbf{o}_t$) are always **sigmoid** $(0, 1)$; candidate state $\tilde{\mathbf{c}}_t$ is **tanh** $(-1, 1)$.
> 4. **LayerNorm variance (`nb2` C35):** Square *inside* the sum: $\frac{1}{D}\sum (y_j - \mu)^2$, never $\frac{1}{D}(\sum y_j - \mu)^2 \equiv 0$.
> 5. **Non-stacking Transformer encoder (`transformers_model.py` L522–524):** Reassign `enc = block(enc)` through the full encoder stack *before* starting the decoder loop; otherwise you run $L$ parallel 1-layer encoders.
> 6. **Double-slice shift (`transformers_model.py` L585–587):** Slicing `[:, :-1]` twice drops the final character and hard-caps accuracy at $7/8 = 87.5\%$.
> 7. **Official `SVMText` starter (`MLMI13/Classifiers.py` L161–164):** Check every `ngrams` loop appends `bigram`/`trigram`, never `term`.
> 8. **BLEU & Teacher-Forcing typos (`MLMI8/2` L62, `4F10.tex` L433):** BLEU defines $p_n = \sum \bar{c}_n / \sum c_n$ (unlogged!), and teacher-forcing NLL requires the leading minus sign $-\sum \log P$.

### Q1 *(BPTT Vanishing vs. Exploding Gradient Bounds)*
An Elman RNN has $\mathbf{h}_t = \phi(\mathbf{W}_{hh}\mathbf{h}_{t-1} + \mathbf{W}_{xh}\mathbf{x}_t)$ over lag $\Delta = t - k = 20$. Bound the Jacobian product norm when (a) $\gamma_\phi \|\mathbf{W}_{hh}\|_2 = 0.5$ and (b) $\gamma_\phi \|\mathbf{W}_{hh}\|_2 = 1.5$.

**Worked Answer:**
Using $\|\prod_{s=k+1}^t \mathbf{J}_s\|_2 \le (\gamma_\phi \|\mathbf{W}_{hh}\|_2)^{t-k}$:
- (a) $0.5^{20} = \mathbf{9.536743 \times 10^{-7}}$ (vanishes by over six orders of magnitude).
- (b) $1.5^{20} = \mathbf{3{,}325.2567}$ (explodes exponentially unless clipped).

### Q2 *(Scaled Dot-Product Attention Variance)*
For i.i.d. zero-mean unit-variance entries in $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{64}$, compare the standard deviation of the attention logit with and without $1/\sqrt{d_k}$ scaling.

**Worked Answer:**
$\operatorname{Var}(\mathbf{q}^\top\mathbf{k}) = d_k = 64 \implies \mathrm{std} = \sqrt{64} = \mathbf{8.0}$ unscaled. Dividing by $\sqrt{64} = 8$ gives $\operatorname{Var} = 1.0 \implies \mathrm{std} = \mathbf{1.0}$.

### Q3 *(Zipf's Law Frequency Ratio)*
In a corpus following Zipf's Law with exponent $s = 1.2$, how many times more frequent is the rank-1 word than the rank-10 word?

**Worked Answer:**
$$\frac{F(1; s, |V|)}{F(10; s, |V|)} = \frac{1^{-1.2}}{10^{-1.2}} = 10^{1.2} = \mathbf{15.848932}.$$

### Q4 *(Okapi BM25 Saturation)*
For a document with average length $|d| = \mathrm{avdl}$, $k_1 = 1.2$, $b = 0.75$, compute the document TF factor $\frac{(k_1+1)f}{K_d + f}$ at $f \in \{0, 1, 5, 20\}$ and state its asymptotic ceiling as $f \to \infty$.

**Worked Answer:**
$K_d = 1.2((1 - 0.75) + 0.75 \cdot 1) = 1.2$. Evaluating $\frac{2.2 f}{1.2 + f}$:
- $f = 0 \implies \mathbf{0.000000}$; $f = 1 \implies 2.2/2.2 = \mathbf{1.000000}$; $f = 5 \implies 11/6.2 = \mathbf{1.774194}$; $f = 20 \implies 44/21.2 = \mathbf{2.075472}$.
- Asymptotic ceiling as $f \to \infty$: $k_1 + 1 = \mathbf{2.2}$.

### Q5 *(Exact Sign Test with Zero Ties)*
Model $B$ beats Model $A$ on 10 out of 10 non-tied examples ($t = 0, n_+ = 10, n_- = 0$). Compute the exact two-tailed $p$-value and state significance at $\alpha = 0.05$.

**Worked Answer:**
$n = 10, k = 0$. The two-tailed $p$-value is
$$p = 2 \cdot 0.5^{10}\binom{10}{0} = \frac{2}{1024} = \mathbf{0.00195312} < 0.05 \implies \text{significant}.$$

### Q6 *(Postcode Double-Slice Accuracy Cap & EMNIST Patch Space)*
(a) Why did `transformers_model.py` cap reported accuracy on length-8 postcodes at `0.8750`? (b) How many distinct binary $4\times 4$ patches exist (correcting `nb2` Cell 13)?

**Worked Answer:**
- (a) Slicing `output[:, :-1]` and `t[:, :-1]` twice drops the final character (scoring only 7 positions) while lines 617/642 still divide by `total * 8`, hard-capping accuracy at $7/8 = \mathbf{0.8750}$.
- (b) A $4\times 4$ patch has $16$ binary pixels, giving $2^{16} = \mathbf{65{,}536}$ distinct patches (not $2^{24} = 16{,}777{,}216$).

### Q7 *(Teacher-Forcing NLL Sign & GELU Evaluation)*
(a) A decoder assigns gold next-token probabilities $(0.8, 0.5, 0.9)$ across 3 positions. Compute the correct teacher-forcing NLL (nats) and compare with `Part-IIB-Notes/4F10.tex` L433. (b) Evaluate $\mathrm{GELU}(1.0)$.

**Worked Answer:**
- (a) $\mathcal{L} = -(\ln 0.8 + \ln 0.5 + \ln 0.9) = -(-0.223144 - 0.693147 - 0.105361) = \mathbf{1.021651\text{ nats}}$. Source L433 omits the minus sign and erroneously yields $-1.021651$.
- (b) $\mathrm{GELU}(1.0) = 1.0 \cdot \frac{1}{2}[1 + \operatorname{erf}(1/\sqrt{2})] = \Phi(1.0) = \mathbf{0.841345}$.

### Q8 *(WER vs. TER)*
On a reference sentence of length $N_{\mathrm{ref}} = 5$, an MT hypothesis requires $1$ substitution, $1$ deletion, $1$ insertion, and $1$ block shift. Compute WER and TER.

**Worked Answer:**
- $\mathrm{WER} = (1 + 1 + 1) / 5 = \mathbf{0.60}$ (block shift must be counted as deletions + insertions if unmodeled).
- $\mathrm{TER} = (1 + 1 + 1 + 1) / 5 = \mathbf{0.80}$.

### Q9 *(METEOR Score)*
An MT hypothesis achieves unigram precision $P = 0.8$, recall $R = 0.6$, with $m_{\mathrm{match}} = 4$ matched unigrams arranged in $n_{\mathrm{ch}} = 2$ contiguous chunks. Compute $F_{\mathrm{mean}}$, fragmentation penalty $\mathrm{pen}$, and METEOR.

**Worked Answer:**
- $F_{\mathrm{mean}} = \frac{10(0.8)(0.6)}{0.6 + 9(0.8)} = \frac{4.8}{7.8} = \mathbf{0.615385}$.
- $\mathrm{pen} = 0.5(2/4)^3 = 0.5(0.125) = \mathbf{0.062500}$.
- $\mathrm{METEOR} = 0.615385 \times (1 - 0.062500) = \mathbf{0.576923}$.

### Q10 *(Self-Normalized Softmax Penalty)*
A 2-class output layer produces unnormalized negative energies $(-1, +1)$ (so logits are $+1, -1$). Compute the partition function $Z$ and the self-normalization penalty $[\ln Z]^2$ (with $\alpha_{\mathrm{sn}} = 1$).

**Worked Answer:**
- $Z = e^{1} + e^{-1} = 2.718282 + 0.367879 = \mathbf{3.086161}$.
- $\ln Z = \mathbf{1.126928\text{ nats}}$.
- Penalty $[\ln Z]^2 = 1.126928^2 = \mathbf{1.269967}$.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `MLMI/4F10_Deep_Learning_and_Structured_Data/` | **1 notebook:** `02_Neural_Networks.ipynb` (16 cells) | 3 sibling notebooks (`01`, `03`, `04` — Ch. 07/10/12/15), 20 PNGs (`images/image01.png`–`image20.png`), 8 `.ipynb_checkpoints/` |
| `MLMI/MLMI8_Statistical_Machine_Translation/` | **4 notebooks:** `1_Introduction.ipynb` (4 cells), `2_Statistical_Machine_Translation.ipynb` (4 cells), `3_Neural_Machine_Translation.ipynb` (4 cells), `4_Statistical_Models_for_Word_Alignment_in_Translation.ipynb` (6 cells) | 16 PNGs, 1 PPTX (`images/figures.pptx`), 4 `.ipynb_checkpoints/` |
| `Part-IIB-Notes/` | **1 `.tex` file:** `4F10.tex` (598 lines; L330–520 sequence/Transformer/teacher-forcing inspected) | `4F10.pdf`, 12 PNGs in `figures/4F10/` |
| `MLMI13/` | **9 files:** `README.md`, `Analysis.py`, `Classifiers.py`, `Corpora.py`, `Extensions.py`, `Lexicon.py`, `Statistics.py`, `practical.py`, `practical.ipynb` | 4,005 corpus/archive files (`data/reviews/` 2,000 `.tag` + 2,000 `.txt`, 2 `.tar.gz`, 2 `.zip`, `data/sent_lexicon`) + 6 `.ipynb_checkpoints/` |
| `UCL-MSc-DSML/COMP0084 Information Retrieval and Data Mining/` | **9 files:** `Coursework 1/task{1..4}.py`, `requirements.txt`, `Coursework 1/README.md`, `Coursework 2/README.md` (1-byte `[STUB ONLY]`), `Notes/README.md`, `README.md` | 13 PDFs (`Coursework 1/{Questions,report}.pdf` + 11 lecture PDFs in `Notes/`, `E-P1-15`) |
| `dl_for_computer_vision/` | **5 files:** `lecture_notes_2.ipynb` (75 cells), `rnn.py` (822 lines; L1–310 inspected), `transformers_model.py` (1,739 lines; L1–900, L1335–1380, L1590–1660 inspected), `requirements.txt`, `LICENSE` | `api_key.txt` (security `E-P0-01` — **never read, printed, or copied**), out-of-scope notebooks/modules (Ch. 14/15/17), 92 media files (incl. `images/mhsa_lookahead.svg`), `data/`, `networks/*.json` |
| `ucl-machine-learning-msc/comp0087-statistical-natural-language-processing/` | **1 file:** `README.md` | `lecture-notes-official/week1-nlp-basics.pdf` (47 pp scanned, 0 chars — **`[UNVERIFIED / SKIPPED]`** `E-P1-13`); `lecture-notes-official/week2-mt.pdf` (69 pp `QuantHaLL` guide — no `pdftotext`/poppler on offline VM; summary grounded strictly in verified text extraction logged in `inventories/cluster2_ucl_cl.md` §10.5) |

### B. Errata Resolution Register

| Erratum ID | Source & Location | Resolution in Chapter 18 |
|---|---|---|
| `E-P0-13` | `MLMI/MLMI8/2_Statistical_Machine_Translation.ipynb` C3 (L62) | Corrected `\log p_n(T,R)` LHS typo to unlogged modified precision $p_n(T,R) = \sum_i \bar{c}_n^i / \sum_i c_n^i$ (§18.4.4, Worked Ex. 18.4). |
| `E-P0-14` | `Part-IIB-Notes/4F10.tex` L433 | Restored leading minus sign on teacher-forcing cross-entropy NLL (§18.3.5, Q7). |
| `E-P0-21` | `dl_for_computer_vision/transformers_model.py` L358–359, L522–524, L585–587, L617, L642, L788, L1628 | Fixed sequential encoder reassignment (`enc = block(enc)`), removed double `[:, :-1]` slice (restoring `100%` max accuracy vs. `87.5%`), unpacked `generate_2d_frequencies` tuple in `FixedGridPosition`, removed `SupervisionKind` trailing commas, and documented prepending `start_token` in `postcodes_slider_data` (§18.3.4, §18.3.6, `L25`). |
| `E-P0-22` | `dl_for_computer_vision/lecture_notes_2.ipynb` C13, C22, C35; `rnn.py` | Corrected $2^{24} \to 2^{16} = 65{,}536$ binary $4\times 4$ patches (Q6), swapped LSTM gates ($\mathbf{i}_t = \sigma, \tilde{\mathbf{c}}_t = \tanh$, §18.3.2, Worked Ex. 18.3), LayerNorm variance square *inside* sum (§18.3.4, Worked Ex. 18.3), and added missing `ManualLSTM` implementation (`L25`). |
| `E-P0-23` | `MLMI13/{Classifiers.py:161-164, Lexicon.py:1-2,19,25}` | Fixed `SVMText.extractReviewTokens` to append `bigram`/`trigram` (not `term`) with empty-review guard (`L24`), aligned `LexiconEntry(polarity, magnitude)` order, and dropped duplicate import (§18.2.1, §18.2.3). |
| `E-P0-32` | `UCL-MSc-DSML/COMP0084/Coursework 1/task{1..4}.py` | Fixed regex tokenizer vs. `isalpha()`, `set` vocab + `enumerate` positional index, unique-term BM25 loop + parameter scope + Lucene non-negative IDF note, and OOV-safe Dirichlet QL vs. `-inf` collapse (§18.1, Worked Ex. 18.1, `L24`). |
| `E-P1-06` | `dl_for_computer_vision/rnn.py` L215–228 | Added explicit `torch.no_grad()` & `forward()` PyTorch 2.x hygiene in `L25` (`beam_search_decode`). |
| `E-P1-11` | `UCL-MSc-DSML/COMP0084/Coursework 2/README.md` | Confirmed 1-byte placeholder; tagged `[STUB ONLY]`, zero fabricated tasks. |
| `E-P1-13` | `ucl-machine-learning-msc/comp0087/.../week1-nlp-basics.pdf` | 47 pp rasterized slide deck (0 chars); tagged **`[UNVERIFIED / SKIPPED]`**. |
| `E-P1-15` | `UCL-MSc-DSML/COMP0084` 13 PDFs | Tagged `[UNVERIFIED / SKIPPED]`. |
| `E-P1-17` | `dl_for_computer_vision/images/mhsa_lookahead.svg` + `MLMI` PNGs | Attention masking & Transformer math written explicitly in clean LaTeX/code (§18.3.4). |
| `E-P2-04` | `dl_for_computer_vision/LICENSE` | MIT License (c) 2024 Matthew A. Johnson attributed here. |
| `E-P2-06` | `requirements.txt` (`dl_for_cv`, `COMP0084`) | Noted missing `drawsvg` / `torchvision>=0.19` in `dl_for_cv` and `scikit-learn`/`pandas` notes. |
| `E-P2-14` | `MLMI13` (`README.md`, `Analysis.py`, `practical.py`, `Classifiers.py`), `COMP0084` (`task4.py`) | Fixed `get_std_deviation()` 11-iteration bug (`L24`), noted `"Evaluation.py"`/`"scikit"`/`"signifance"`/duplicate `svmlight_dir` docstrings/`"laplaced"`/`"lidstone correlation"` without propagating typos. |

### C. Additional Inline Mathematical & Code Typos Fixed Directly from Source
- **`MLMI/MLMI8/3_Neural_Machine_Translation.ipynb` C2:** GRU reset-state line wrote `U_r(r_j \odot h_{j-1}) + b_r` (reusing gate params) and update line wrote `u_j \odot \tilde{h}_{j-1}` (stale index); corrected to `U_h(r_t \odot h_{t-1}) + b_h` and `u_t \odot \tilde{h}_t` (§18.3.2). LSTM note listed candidate `g` as sigmoid; corrected to `tanh`.
- **`MLMI/MLMI8/4_Statistical_Models_for_Word_Alignment_in_Translation.ipynb` C1, C4:** Model-1 line labeled `p_{M2}` instead of `p_{M1}`, and Model-1 joint line wrote `p_T(f_j | e_i)` instead of `p_T(f_j | e_{a_j})`; corrected in §18.4.2.
- **`MLMI13/Statistics.py` L27–30:** Exact two-tailed Sign Test can exceed `1.0` when `n` is even and `k = n/2` (e.g., `ties=4, plus=3, minus=3` gives raw `1.246094`); clamped to `min(Decimal(1), p_val)` in `L24` and Worked Ex. 18.2.
- **`dl_for_computer_vision/transformers_model.py` L539:** `compute_accuracy` used `len(actual_labels)` (batch size `B`) instead of `actual_labels.numel()` (`B * L`); `compute_postcode_loss_and_accuracy` in `L25` returns exact token mean via `.mean().item()`.

### D. Verification Environment Note
- **Offline VM constraint:** `numpy`, `scipy`, `pandas`, `nltk`, `sklearn`, `gensim`, `torch`, `matplotlib`, and `pdftotext`/poppler are absent on this offline VM (no `pip`/`apt`). Every numerical value in Worked Examples 18.1–18.4 and Q1–Q10 was verified with pure Python 3.12 stdlib (`/tmp/m18_verify/verify_m18_math.py`). All Python code blocks in `L24` and `L25` were syntax-checked via `ast.parse` and `py_compile`, and the pure-Python `L24` logic was executed and asserted directly. Third-party runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
