# Chapter 04 — Information Theory, Coding & Signal Processing Foundations

> **Module:** `M04` (Part I — Maths & Stats Foundations) | **Difficulty:** Intermediate → Advanced | **Estimated Reading Time:** 4.0 h | **Lab Time:** 2.0 h | **Companion Lab:** `L03` (*2D FFT, Filtering & Wiener Signal Lab*)

### Prerequisites
- **Chapter 01 (`M01`):** column vectors, Hermitian transpose $\mathbf{A}^H$, orthogonality/orthonormality, Vandermonde matrices, spectral theorem for symmetric matrices, and $\ell_2$/Frobenius norms.
- **Chapter 02 (`M02`):** discrete/continuous probability, product/sum/Bayes rules, expectation/variance/covariance, WLLN (via Markov/Chebyshev), WSS processes, AR/MA/ARMA models, and KL divergence.
- **Chapter 03 (`M03`):** Neyman–Pearson Lemma, Chernoff–Stein Lemma, empirical distributions $\hat{P}_n$, Fisher information, and the Cramér–Rao Lower Bound (cross-referenced in §04.2 without duplicating proofs).
- Everything additional — complex roots of unity, unilateral $z$-transform, finite-field number theory/algebra, polar integrals, and Bessel functions $J_0/J_1/I_0$ — is introduced self-contained in **§04.0**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Manipulate complex roots of unity, the unilateral $z$-transform (ROC, poles/zeros, $z = e^{sT}$), modular arithmetic/CRT/Lagrange's theorem, polar integrals, and Bessel functions ($J_0, J_1, I_0$).
2. Prove the entropy chain rule, AEP and all three typical-set properties, the Fixed-Rate Lossless Coding Theorem (achievability + converse), Kraft's inequality, and construct optimal Huffman and Arithmetic codes.
3. Prove Gibbs' inequality, the Log-Sum Inequality, joint convexity of KL, the Data Processing Inequality, Pinsker's inequality, Poisson Approximation I & II, **Shannon's Channel Coding Theorem (achievability + converse via Fano)**, and AWGN channel capacity.
4. Analyze $(N,K)$ linear block codes over $\mathrm{GF}(q)$, prove the Singleton Bound and **MacWilliams Identity**, run LDPC BEC **Density Evolution** and **Sum–Product BP** (probability and LLR domains), perform arithmetic/DFT in $\mathrm{GF}(p^k)$, derive **Blahut's Theorem** and Reed–Solomon codes, and prove **RSA** correctness.
5. Prove 3-way discrete BIBO stability, the Final Value Theorem, the 7-step discrete Nyquist criterion, DFT orthogonality/circular convolution/Parseval, 2-stage **Cooley–Tukey FFT**, Butterworth + Tustin and linear-phase FIR window design, continuous-time white-noise PSD, **non-causal & FIR Wiener filters**, and the **Matched Filter**.
6. Derive the 2D FT/inverse/convolution theorem, 2D rectangular & **diamond sampling**, `fftshift`/`ifftshift` modulation, zero-phase filter symmetry, circularly symmetric **Bessel $J_0/J_1$** 2D filters, and Kaiser/rotated 2D windows — and complete Lab **`L03`**.

---

## `04.0` Prerequisite Bridge: Complex Numbers, $z$-Transform, Finite Fields & Polar Integrals

### Unified Notation Bridge

| Concept | Canonical Symbol (This Textbook) | Source Variants Replaced |
|---|---|---|
| Imaginary unit | $j = \sqrt{-1}$ | Engineering convention across `3F1`, `3F3`, `4F8` |
| Vectors & matrices | Column vectors $\mathbf{x}$, matrices $\mathbf{A}$, $\mathbf{A}^\top$, $\mathbf{A}^H$ | `3F1`: $\vec{x}$, $\mathbf{F}^\star$; `3F7`/`4F5`: row vectors $\underline{x}$ (**kept explicit inside §04.3 coding** $\mathbf{c} = \mathbf{u}\mathbf{G}$) |
| Norms & inner product | $\|\mathbf{x}\|_2$, $\langle \mathbf{x}, \mathbf{y}\rangle = \mathbf{y}^H \mathbf{x}$ | `3F3`: `|s|`; `3F1`: $\vec{x}\cdot\vec{y}$ |
| Entropy (units mandatory!) | $H(X)$ (**nats**, $\ln$), $H_2(X)$ (**bits**, $\log_2$), $h(X)/h_2(X)$ (differential) | `3F7`: bare `log` = $\log_2$; `4F5`: $H_e$ (nats) vs $H$ (bits) |
| KL divergence & Mutual Info | $D_{\mathrm{KL}}(P\|Q)$ (**nats**), $D_{\mathrm{KL},2}(P\|Q)$ (**bits**), $I(X;Y)$ / $I_2(X;Y)$ | `3F7`: $D(P\|Q)$; `4F5`: $D_e$, $D$ |
| Remainder modulo $m$ | $R_m(n) = n \bmod m \in \{0, \ldots, m-1\}$ | Matches `3F1` and `4F5` |
| Normalized digital frequency | $\Omega = \omega T$ (rad/sample); $f_{\mathrm{norm}} = f/f_s$ (cycles/sample) | `3F1`: $\theta = \omega T$; `4F8`: $\omega'_i = \omega_i \Delta_i$ |
| Sinc convention | $\operatorname{sinc}(x) = \frac{\sin x}{x}$ (unnormalized); $\operatorname{sinc}_\pi(x) = \frac{\sin(\pi x)}{\pi x}$ (normalized) | `3F1`/`4F8` use unnormalized $\sin(x)/x$ |
| Noise variance | $\sigma_n^2$ (AWGN channel), $\sigma_v^2$ (additive signal noise) | `3F7`: $\sigma^2$; `3F3`: $\sigma_v^2$ |
| Binary entropy | $H_2(p) = -p\log_2 p - (1-p)\log_2(1-p)$ (bits) | Matches `3F7` |

### 1. Complex Numbers, Roots of Unity & Argument Principle

Any complex number $z = x + jy = r e^{j\theta}$ satisfies $|z| = r = \sqrt{x^2 + y^2}$, $\arg(z) = \theta = \operatorname{atan2}(y, x)$, and $z^* = x - jy = r e^{-j\theta}$. Euler's identity $e^{j\theta} = \cos\theta + j\sin\theta$ yields $\cos\theta = \frac{1}{2}(e^{j\theta} + e^{-j\theta})$ and $\sin\theta = \frac{1}{2j}(e^{j\theta} - e^{-j\theta})$.

For integer $N \ge 1$, the **primitive $N$-th root of unity** is
$$W_N \triangleq e^{-j \frac{2\pi}{N}}.$$
Its powers satisfy:
1. **Periodicity:** $W_N^N = 1$ and $W_N^k = W_N^{R_N(k)}$ (by Euclid's division $k = qN + r$, $W_N^{qN+r} = (W_N^N)^q W_N^r = W_N^r$).
2. **Conjugate reciprocity:** $(W_N^k)^* = e^{+j \frac{2\pi}{N} k} = W_N^{-k} = W_N^{N-k}$.
3. **Geometric sum (orthogonality):** For any integer $m$,
   $$\sum_{k=0}^{N-1} W_N^{km} = \begin{cases} N, & m \equiv 0 \pmod{N}, \\[4pt] \dfrac{1 - W_N^{mN}}{1 - W_N^m} = 0, & m \not\equiv 0 \pmod{N}. \end{cases}$$

**Argument Principle (encirclement property):** If a rational function $F(z) = A \prod_{i=1}^m (z - z_i) / \prod_{i=1}^n (z - p_i)$ has no zeros or poles on a simple positively oriented (counterclockwise) closed contour $\Gamma$, then the net change in $\angle F(z)$ around $\Gamma$ is $2\pi(N_{z,\mathrm{in}} - N_{p,\mathrm{in}})$, where $N_{z,\mathrm{in}}$ and $N_{p,\mathrm{in}}$ count zeros and poles inside $\Gamma$ (with multiplicity). Thus the number of counterclockwise encirclements of the origin by $F(\Gamma)$ is $\mathcal{C} = N_{z,\mathrm{in}} - N_{p,\mathrm{in}}$.

### 2. The Unilateral $z$-Transform & DTFT Link

For a discrete-time sequence $\{u_k\}$ (possibly two-sided, though the one-sided transform ignores $k < 0$), the **unilateral $z$-transform** is the formal power series in $D = z^{-1}$:
$$U(z) = \mathcal{Z}[\{u_k\}] \triangleq \sum_{k=0}^{\infty} u_k z^{-k}.$$
For a geometric sequence $u_k = q^k$ ($k \ge 0$),
$$U(z) = \sum_{k=0}^\infty (q z^{-1})^k = \frac{1}{1 - q z^{-1}} = \frac{z}{z - q}, \qquad \text{ROC: } |z| > |q|.$$
The **Region of Convergence (ROC)** is the set of $z \in \mathbb{C}$ where the series converges absolutely.

**Core properties & transform pairs:**
- **Linearity & parameter differentiation:** $\mathcal{Z}[\alpha x_k + \beta y_k] = \alpha X(z) + \beta Y(z)$, and $\mathcal{Z}[\frac{\mathrm{d}}{\mathrm{d}q} u_k] = \frac{\mathrm{d}}{\mathrm{d}q} U(z)$. Applying this to $q^k$ yields
  $$\mathcal{Z}[k q^{k-1}] = \frac{z^{-1}}{(1 - q z^{-1})^2} = \frac{z}{(z - q)^2} \quad (|z| > |q|),$$
  and by repeated differentiation / negative binomial expansion, for any integer $l \ge 1$,
  $$\mathcal{Z}\!\left[\frac{(k + l - 1)!}{k!(l - 1)!}\, q^k\right] = \frac{1}{(1 - q z^{-1})^l} \quad (|z| > |q|).$$
- **Damped/undamped sinusoids & exponential scaling:**
  $$\mathcal{Z}[\cos(\alpha k)] = \frac{1 - z^{-1}\cos\alpha}{1 - 2 z^{-1}\cos\alpha + z^{-2}}, \qquad \mathcal{Z}[\sin(\alpha k)] = \frac{z^{-1}\sin\alpha}{1 - 2 z^{-1}\cos\alpha + z^{-2}}, \qquad \mathcal{Z}[r^k u_k] = U(r^{-1} z).$$
- **Time delay ($d \ge 1$):** $\mathcal{Z}[\{u_{k-d}\}] = \sum_{i=1}^d u_{-i} z^{-(d-i)} + z^{-d} U(z)$; for causal signals ($u_k = 0$ for $k < 0$), $\mathcal{Z}[\{u_{k-d}\}] = z^{-d} U(z)$.
- **Time advance ($d \ge 1$):** $\mathcal{Z}[\{u_{k+d}\}] = z^d U(z) - \sum_{i=0}^{d-1} u_i z^{d-i}$.
- **Initial Value Theorem (IVT):** $u_0 = \lim_{z \to \infty} U(z)$.
- **Convolution:** For causal sequences $(a * b)_k = \sum_{i=0}^k a_i b_{k-i}$, multiplying power series gives $\mathcal{Z}[a * b] = A(z) B(z)$.
- **Conjugate symmetry (real sequences):** $S(z^*) = [S(z)]^*$, hence on $z = e^{j\Omega}$: $|S(e^{-j\Omega})| = |S(e^{j\Omega})|$ and $\angle S(e^{-j\Omega}) = -\angle S(e^{j\Omega})$.
- **Laplace link:** Sampling $w_s(t) = \sum_{k=0}^\infty w(kT)\delta(t - kT)$ gives Laplace transform $W_s(s) = \sum_{k=0}^\infty w(kT) e^{-skT} = \mathcal{Z}[\{w_k\}]\big|_{z = e^{sT}}$.
- **DTFT:** For two-sided $\{u_k\}$, $U(e^{j\Omega}) = \sum_{k=-\infty}^\infty u_k e^{-jk\Omega}$ with inverse $u_k = \frac{1}{2\pi}\int_{-\pi}^\pi U(e^{j\Omega}) e^{jk\Omega}\,\mathrm{d}\Omega$. For causal sequences, the DTFT equals $U(z)$ evaluated on the unit circle $z = e^{j\Omega}$ (provided the unit circle lies in the ROC). Moreover, if $u_{-k} = u_k^*$ (Hermitian symmetry), then $U(e^{j\Omega}) \in \mathbb{R}$.

### 3. Number Theory & Abstract Algebra Bridge (`4F5` Ch. 2)

**Euclid's Division Theorem:** For any integers $n$ and $d \neq 0$, there exist unique integers $q, r$ such that $n = qd + r$ with $0 \le r < |d|$. Denote the remainder $r = R_d(n)$; remainders obey $R_d(n + kd) = R_d(n)$, $R_d(k + n) = R_d(R_d(k) + R_d(n))$, and $R_d(kn) = R_d(R_d(k) R_d(n))$.

**Greatest Common Divisor (GCD) & Algorithms:** Since $\gcd(n_1 + kn_2, n_2) = \gcd(n_1, n_2)$:
- **Euclid's Algorithm:** Repeatedly set $(n_1, n_2) \leftarrow (n_2, R_{n_2}(n_1))$ until $n_2 = 0$; return $n_1$.
- **Stein's Binary GCD:** Uses only halving and subtraction: (i) both even $\Rightarrow 2\gcd(n_1/2, n_2/2)$; (ii) $n_1$ even, $n_2$ odd $\Rightarrow \gcd(n_1/2, n_2)$; (iii) both odd ($n_1 \ge n_2$) $\Rightarrow \gcd((n_1 - n_2)/2, n_2)$.
- **Bézout's Identity (GCD Theorem):** For $(n_1, n_2) \neq (0, 0)$, there exist integers $a, b$ with $\gcd(n_1, n_2) = a n_1 + b n_2$. **Extended Euclid** maintains $a_i^{(k)} n_1^{(0)} + b_i^{(k)} n_2^{(0)} = n_i^{(k)}$ ($i=1,2$) initialized to $(1,0), (0,1)$, updating $(a_1, b_1) \leftarrow (a_2, b_2)$ and $(a_2, b_2) \leftarrow (a_1 - q a_2, b_1 - q b_2)$ with $q = \lfloor n_1/n_2 \rfloor$ until $n_2 = 0$.

**Primes & Fundamental Theorem of Arithmetic (FTA):** Every integer $n > 1$ is uniquely a product of primes (up to ordering). Euclid's proof gives infinitely many primes; the **Prime Number Theorem** states $\pi(n) / (n/\ln n) \to 1$ as $n \to \infty$. Two integers are **coprime** if $\gcd(n_1, n_2) = 1$.

**Theorem 4.0.1 (Chinese Remainder Theorem — CRT):** Let $m_1, \ldots, m_k$ be pairwise coprime positive integers and $m = \prod_{i=1}^k m_i$. For any residues $0 \le r_j < m_j$, there exists a **unique** $n \in \{0, \ldots, m-1\}$ such that $R_{m_j}(n) = r_j$ for all $j = 1, \ldots, k$.

*Constructive Proof:* Define $u_j = m / m_j$. Since $\gcd(u_j, m_j) = 1$, Bézout yields $a_j m_j + b_j u_j = 1$, so $R_{m_j}(b_j u_j) = 1$ while $R_{m_t}(b_j u_j) = 0$ for all $t \neq j$ (as $m_t \mid u_j$). Setting
$$n = R_m\!\left(\sum_{j=1}^k r_j b_j u_j\right)$$
satisfies $R_{m_t}(n) = R_{m_t}(r_t b_t u_t) = r_t$ for every $t$. For uniqueness, if $n, n' \in \{0,\ldots,m-1\}$ share all residues, each $m_j$ divides $n - n'$; by pairwise coprimality, $m \mid (n - n')$, and $|n - n'| < m$ forces $n = n'$. $\square$

**Algebraic Hierarchy:**
| Structure | Operations | Axioms | Example |
|---|---|---|---|
| Semigroup | $\langle S, \star \rangle$ | Closure, associativity | $\langle \mathbb{N}_+, + \rangle$ |
| Monoid | $\langle S, \star \rangle$ | Semigroup + unique identity $e$ | $\langle \mathbb{Z}_m, \odot \rangle$ |
| Group | $\langle S, \star \rangle$ | Monoid + unique inverse $a^{-1}$ for every $a \in S$ | $\langle \mathbb{Z}_m^*, \odot \rangle$ (units) |
| Abelian Group | $\langle S, \star \rangle$ | Group + commutativity | $\langle \mathbb{Z}_m, \oplus \rangle$ |
| (Commutative) Ring | $\langle S, +, \cdot \rangle$ | $\langle S, +\rangle$ Abelian group; $\langle S, \cdot\rangle$ **monoid** (semigroup if no $1$); distributive laws | $\langle \mathbb{Z}_m, \oplus, \odot \rangle$ |
| Field | $\langle S, +, \cdot \rangle$ | Ring where $\langle S\setminus\{0\}, \cdot\rangle$ is an Abelian group | $\mathrm{GF}(p) = \langle \mathbb{Z}_p, \oplus, \odot \rangle$ |

Here $\mathbb{Z}_m = \{0, \ldots, m-1\}$ with $a \oplus b = R_m(a+b)$ and $a \odot b = R_m(ab)$. An element $a \in \mathbb{Z}_m$ is multiplicatively invertible iff $\gcd(a, m) = 1$ (inverse found by Extended Euclid). The set of units $\mathbb{Z}_m^\times = \{a \in \mathbb{Z}_m : \gcd(a, m) = 1\}$ has size given by **Euler's totient function**: for $m = \prod_{j=1}^k p_j^{e_j}$,
$$\varphi(m) = \prod_{j=1}^k (p_j - 1) p_j^{e_j - 1}.$$
*(Proof via CRT: $a \mapsto (R_{p_j^{e_j}}(a))_{j=1}^k$ is a multiplicative isomorphism, so $a$ is invertible mod $m$ iff each residue is invertible mod $p_j^{e_j}$. Exactly $p_j^{e_j - 1}$ integers in $\{0,\ldots,p_j^{e_j}-1\}$ are divisible by $p_j$, leaving $\varphi(p_j^{e_j}) = p_j^{e_j} - p_j^{e_j - 1} = (p_j - 1) p_j^{e_j - 1}$.)*

**Cyclic Groups, Lagrange, Euler & Fermat:**
- The **order** $\operatorname{ord}(a)$ of $a$ in a finite group $G$ is the least positive integer $d$ with $a^d = e$. If $G = \langle a \rangle$ is cyclic of order $n$, then $\operatorname{ord}(a^r) = n / \gcd(r, n)$, so there are $\varphi(n)$ generators.
- **Cauchy's Theorem:** If a prime $p$ divides $|G|$, then $G$ contains an element of order $p$.
- **Theorem 4.0.2 (Lagrange's Theorem):** If $H$ is a subgroup of a finite group $G$, then $|H|$ divides $|G|$.
  *Proof:* Left cosets $gH = \{gh : h \in H\}$ each have size $|H|$ (left-multiplication by $g$ is injective since $g^{-1}$ exists), cover $G$ (as $g \in gH$), and are either identical or disjoint (if $g_1 h_1 = g_2 h_2$, then $g_2 = g_1 h_1 h_2^{-1}$, so $g_2 H = g_1 H$). Partitioning $G$ into $k$ disjoint cosets yields $|G| = k |H|$. $\square$
- **Corollary (Euler's Theorem):** Applying Lagrange to $G = \mathbb{Z}_m^\times$ (order $\varphi(m)$) gives $a^{\varphi(m)} \equiv 1 \pmod m$ for all $\gcd(a, m) = 1$.
- **Corollary (Fermat's Little Theorem):** For prime $p$ and $p \nmid a$, $a^{p-1} \equiv 1 \pmod p$ (equivalently $a^p \equiv a \pmod p$ for all $a \in \mathbb{Z}$).

### 4. Polar Integrals, 2D Dirac Delta & Bessel Functions

- **2D Dirac delta:** $\iint_{\mathbb{R}^2} \delta(u_1, u_2)\,\mathrm{d}u_1\,\mathrm{d}u_2 = 1$, sifting $\iint f(u_1, u_2)\delta(u_1 - \mu_1, u_2 - \mu_2)\,\mathrm{d}u_1\,\mathrm{d}u_2 = f(\mu_1, \mu_2)$, and Fourier identity $\int_{-\infty}^\infty e^{\pm j\omega t}\,\mathrm{d}\omega = 2\pi\delta(t)$.
- **Polar change of variables:** $\omega_1 = r\cos\theta$, $\omega_2 = r\sin\theta$, $\mathrm{d}\omega_1\,\mathrm{d}\omega_2 = r\,\mathrm{d}r\,\mathrm{d}\theta$, with $n_1 \cos\theta + n_2 \sin\theta = \beta \sin(\theta + \phi)$ where $\beta = \sqrt{n_1^2 + n_2^2}$ and $\tan\phi = n_1/n_2$.
- **Bessel functions of the first kind ($J_0, J_1$):**
  $$J_n(x) = \sum_{k=0}^\infty \frac{(-1)^k}{k!(k+n)!}\left(\frac{x}{2}\right)^{2k+n}, \qquad J_0(x) = \frac{1}{\pi}\int_0^\pi \cos(x\sin\theta)\,\mathrm{d}\theta,$$
  satisfying the exact integral/derivative identity
  $$\frac{\mathrm{d}}{\mathrm{d}x}\bigl[x J_1(x)\bigr] = x J_0(x) \iff \int_a^b x J_0(x)\,\mathrm{d}x = b J_1(b) - a J_1(a),$$
  and the small-argument limit $\lim_{x \to 0} J_1(x)/x = \frac{1}{2}$.
- **Modified Bessel function of the first kind ($I_0$):** Used in the Kaiser window:
  $$I_0(x) = J_0(jx) = \sum_{k=0}^\infty \frac{(x/2)^{2k}}{(k!)^2} \ge 1.$$

### Worked Example 4.0 — Extended Euclid, CRT, Euler Totient & Bessel Values
1. **Extended Euclid on $(240, 46)$:**
   $240 = 5(46) + 10$, $46 = 4(10) + 6$, $10 = 1(6) + 4$, $6 = 1(4) + 2$, $4 = 2(2) + 0$. Back-substituting gives $\gcd(240, 46) = 2 = (-9)(240) + (47)(46)$.
2. **CRT for $n \equiv 2 \pmod 3$, $n \equiv 3 \pmod 5$, $n \equiv 2 \pmod 7$:**
   $m = 3 \cdot 5 \cdot 7 = 105$; $u_1 = 35, u_2 = 21, u_3 = 15$. Modular inverses: $35^{-1} \equiv 2 \pmod 3$, $21^{-1} \equiv 1 \pmod 5$, $15^{-1} \equiv 1 \pmod 7$. Thus
   $$n = R_{105}(2 \cdot 2 \cdot 35 + 3 \cdot 1 \cdot 21 + 2 \cdot 1 \cdot 15) = R_{105}(140 + 63 + 30) = R_{105}(233) = 23.$$
   Check: $23 = 7\cdot 3 + 2 = 4\cdot 5 + 3 = 3\cdot 7 + 2$.
3. **Euler's theorem for $m = 105$:** $\varphi(105) = (3-1)(5-1)(7-1) = 48$, and indeed $R_{105}(2^{48}) = 1$.
4. **Bessel values** (series verified against Simpson quadrature of $\frac{1}{\pi}\int_0^\pi \cos(x\sin\theta)\,\mathrm{d}\theta$ to $< 10^{-15}$):

| $x$ | $J_0(x)$ | $J_1(x)$ | $I_0(x)$ |
|---:|---:|---:|---:|
| $0$ | $1.00000000$ | $0.00000000$ | $1.00000000$ |
| $\pi/2 \approx 1.570796$ | $0.47200122$ | $0.56682409$ | $1.71875385$ |
| $\pi/\sqrt{2} \approx 2.221441$ | $0.09847494$ | $0.55282462$ | $2.67059072$ |
| $\pi \approx 3.141593$ | $-0.30424218$ | $0.28461534$ | $5.47784497$ |
| $4.0$ | $-0.39714981$ | $-0.06604333$ | $11.30192195$ |

---

## `04.1` Entropy, AEP/Typicality, Kraft, Huffman & Arithmetic Coding

### 1. Shannon Entropy, Conditional Entropy & Chain Rule

For a discrete random variable $X$ on a finite alphabet $\mathcal{X}$ with PMF $P(x)$ (convention $0\log 0 = 0$), the **Shannon entropy** is
$$H_2(X) = \mathbb{E}\!\left[\log_2 \frac{1}{P(X)}\right] = -\sum_{x \in \mathcal{X}} P(x)\log_2 P(x) \;\text{ bits}, \qquad H(X) = (\ln 2)\,H_2(X) \;\text{ nats}.$$
For $X \sim \mathrm{Bern}(p)$, the **binary entropy** is $H_2(p) = -p\log_2 p - (1-p)\log_2(1-p)$ bits.

**Fundamental bounds:** $0 \le H_2(X) \le \log_2 |\mathcal{X}|$, with $H_2(X) = 0$ iff $X$ is deterministic, and $H_2(X) = \log_2 |\mathcal{X}|$ iff $P$ is uniform on $\mathcal{X}$ (proved directly in §04.2 via Gibbs' inequality on $D_{\mathrm{KL},2}(P \| U) = \log_2 |\mathcal{X}| - H_2(P) \ge 0$).

**Joint and conditional entropy:**
$$H_2(X, Y) = -\sum_{x, y} P_{XY}(x,y)\log_2 P_{XY}(x,y), \qquad H_2(Y \mid X) = \sum_x P_X(x) H_2(Y \mid X=x) = -\sum_{x,y} P_{XY}(x,y)\log_2 P_{Y|X}(y \mid x).$$

**Theorem 4.1.1 (Chain Rule of Entropy):** For any discrete random variables $X_1, \ldots, X_n$,
$$H_2(X_1, \ldots, X_n) = \sum_{i=1}^n H_2(X_i \mid X_1, \ldots, X_{i-1}).$$
*Proof:* By the probability product rule, $P(x_1,\ldots,x_n) = \prod_{i=1}^n P(x_i \mid x_1,\ldots,x_{i-1})$. Taking $-\log_2$ and expectation,
$$\begin{aligned}
H_2(X_1,\ldots,X_n) &= -\sum_{x_1,\ldots,x_n} P(x_1,\ldots,x_n)\sum_{i=1}^n \log_2 P(x_i \mid x_1,\ldots,x_{i-1}) \\
&= -\sum_{i=1}^n \sum_{x_1,\ldots,x_i} \left(\sum_{x_{i+1},\ldots,x_n} P(x_1,\ldots,x_n)\right) \log_2 P(x_i \mid x_1,\ldots,x_{i-1}) \\
&= -\sum_{i=1}^n \sum_{x_1,\ldots,x_i} P(x_1,\ldots,x_i)\log_2 P(x_i \mid x_1,\ldots,x_{i-1}) = \sum_{i=1}^n H_2(X_i \mid X_1,\ldots,X_{i-1}). \quad \square
\end{aligned}$$
If $X_1, \ldots, X_n$ are mutually independent, $P(x_i \mid x_1,\ldots,x_{i-1}) = P(x_i)$, so $H_2(X_1,\ldots,X_n) = \sum_{i=1}^n H_2(X_i)$.

### 2. Asymptotic Equipartition Property (AEP) & Typical Set

Recall from Chapter 03 (WLLN, proved via Markov and Chebyshev inequalities) that for i.i.d. random variables $Y_1, \ldots, Y_n$ with finite mean $\mu$, $\bar{Y}_n \xrightarrow{p} \mu$.

**Theorem 4.1.2 (AEP):** If $X_1, X_2, \ldots \stackrel{\text{i.i.d.}}{\sim} P_X$ on a finite alphabet $\mathcal{X}$, then
$$-\frac{1}{n}\log_2 P_X^n(X_1, \ldots, X_n) \xrightarrow{p} H_2(X).$$
*Proof:* Let $Y_i = -\log_2 P_X(X_i)$. Since functions of i.i.d. variables are i.i.d., and $\mathcal{X}$ is finite (hence $\mathrm{Var}[Y_1] < \infty$ — note $0^2 \log^2 0 = 0$) with $\mathbb{E}[Y_1] = H_2(X)$, WLLN gives
$$-\frac{1}{n}\log_2 P_X^n(X_1,\ldots,X_n) = -\frac{1}{n}\sum_{i=1}^n \log_2 P_X(X_i) = \frac{1}{n}\sum_{i=1}^n Y_i \xrightarrow{p} \mathbb{E}[Y_1] = H_2(X). \quad \square$$

**Definition ($\epsilon$-Typical Set):** For $\epsilon > 0$ and $n \ge 1$,
$$A_{\epsilon, n} \triangleq \left\{x^n \in \mathcal{X}^n : 2^{-n(H_2(X)+\epsilon)} \le P_X^n(x^n) \le 2^{-n(H_2(X)-\epsilon)}\right\}.$$

**Theorem 4.1.3 (Three Properties of $A_{\epsilon, n}$):**
1. **High probability:** $P_X^n(X^n \in A_{\epsilon, n}) \xrightarrow{n \to \infty} 1$. *(Immediate from AEP since $X^n \in A_{\epsilon, n} \iff |-\frac{1}{n}\log_2 P_X^n(X^n) - H_2(X)| \le \epsilon$.)*
2. **Upper size bound:** $|A_{\epsilon, n}| \le 2^{n(H_2(X)+\epsilon)}$ for all $n \ge 1$.
   *Proof:* $1 = \sum_{x^n \in \mathcal{X}^n} P_X^n(x^n) \ge \sum_{x^n \in A_{\epsilon, n}} P_X^n(x^n) \ge |A_{\epsilon, n}|\, 2^{-n(H_2(X)+\epsilon)}$.
3. **Lower size bound:** For sufficiently large $n$, $|A_{\epsilon, n}| \ge (1 - \epsilon)\, 2^{n(H_2(X)-\epsilon)}$.
   *Proof:* By Property 1, for $n$ large enough, $1 - \epsilon < P_X^n(A_{\epsilon, n}) = \sum_{x^n \in A_{\epsilon, n}} P_X^n(x^n) \le |A_{\epsilon, n}|\, 2^{-n(H_2(X)-\epsilon)}$. $\square$

### 3. Fixed-Rate & Typical-Set Lossless Coding Theorems

**Fixed-rate code (`4F5` Ch. 1 §1.2):** A sequence of codebooks $\{B_n\}$ with $B_n \subseteq \mathcal{X}^n$ defines a fixed-rate code with rate $R_n = \frac{1}{n}\lceil\log_2 |B_n|\rceil$ bits/symbol (or $1 + \lceil\log_2 |B_n|\rceil$ bits if flagging errors) and block error probability $P_e^{(n)} = P_X^n(X^n \notin B_n)$.

**Theorem 4.1.4 (Fixed-Rate Lossless Coding Theorem):** For an i.i.d. finite-alphabet source with entropy $H_2(X)$:
- **(a) Achievability:** For any $\epsilon > 0$, choosing $B_n^* = A_{\epsilon, n}$ yields $P_e^{(n)} \to 0$ with rate $R_n \le H_2(X) + \epsilon + \frac{2}{n}$ bits/symbol (including a 1-bit flag for in-set/out-of-set encoding).
- **(b) Converse:** For any sequence of fixed-rate codes $\{B_n\}$ with $P_e^{(n)} \to 0$, and any $\epsilon > 0$, we have $R_n \ge H_2(X) - \epsilon$ for all sufficiently large $n$.

*Proof of (b):* Write $P_*^{(n)} = P_X^n(X^n \notin A_{\epsilon/2, n}) \to 0$. Using inclusion–exclusion,
$$P_X^n(B_n \cap A_{\epsilon/2, n}) = P_X^n(B_n) + P_X^n(A_{\epsilon/2, n}) - P_X^n(B_n \cup A_{\epsilon/2, n}) \ge 1 - P_e^{(n)} - P_*^{(n)}.$$
For sufficiently large $n$, $P_e^{(n)} + P_*^{(n)} < \frac{1}{2}$, so $P_X^n(B_n \cap A_{\epsilon/2, n}) > \frac{1}{2}$. Since every $x^n \in A_{\epsilon/2, n}$ satisfies $P_X^n(x^n) \le 2^{-n(H_2(X) - \epsilon/2)}$,
$$\frac{1}{2} < \sum_{x^n \in B_n \cap A_{\epsilon/2, n}} P_X^n(x^n) \le |B_n \cap A_{\epsilon/2, n}|\, 2^{-n(H_2(X) - \epsilon/2)} \le |B_n|\, 2^{-n(H_2(X) - \epsilon/2)}.$$
Taking $\frac{1}{n}\log_2$ yields $R_n \ge \frac{1}{n}\log_2 |B_n| > H_2(X) - \frac{\epsilon}{2} - \frac{1}{n} \ge H_2(X) - \epsilon$ for $n \ge 2/\epsilon$. $\square$

**Variable-length typical-set compression (zero error, `3F7`):** Prefix every $x^n \in A_{\epsilon, n}$ by flag bit `0` plus a $\lceil n(H_2(X)+\epsilon)\rceil$-bit index (length $\le n(H_2(X)+\epsilon)+2$); prefix every $x^n \notin A_{\epsilon, n}$ by flag bit `1` plus a $\lceil n\log_2|\mathcal{X}|\rceil$-bit raw index (length $\le n\log_2|\mathcal{X}|+2$). This uniquely encodes all $|\mathcal{X}|^n$ sequences. Taking $n$ large enough that $P_X^n(X^n \notin A_{\epsilon, n}) \le \epsilon$,
$$\mathbb{E}[\ell(X^n)] \le (1)\bigl(n(H_2(X)+\epsilon)+2\bigr) + \epsilon\bigl(n\log_2|\mathcal{X}|+2\bigr) \le n\!\left(H_2(X) + \epsilon(1 + \log_2|\mathcal{X}|) + \frac{2}{n}\right) \text{ bits}.$$
(Here $2\sum_{x^n \in A_{\epsilon,n}} P(x^n) + 2\sum_{x^n \notin A_{\epsilon,n}} P(x^n) = 2$ yields the tighter bound $n(H_2(X)+\epsilon) + \epsilon n\log_2|\mathcal{X}| + 2$.)

### 4. Prefix-Free Codes, Kraft's Inequality & Source Coding Converse

A binary code $C : \mathcal{X} \to \{0,1\}^*$ is **uniquely decodable** if its extension $C(x_1 \cdots x_n) = C(x_1)\cdots C(x_n)$ is injective for all $n \ge 1$, and **prefix-free (instantaneously decodable)** if no codeword is a prefix of another. Every prefix-free code is uniquely decodable (the converse is false, e.g., $\{0, 01\}$).

**Theorem 4.1.5 (Kraft's Inequality):** A binary prefix-free code for an $M$-symbol alphabet with codeword lengths $\{\ell_1, \ldots, \ell_M\}$ exists **if and only if**
$$\sum_{i=1}^M 2^{-\ell_i} \le 1.$$
*Proof (binary tree):* Let $\ell_{\max} = \max_i \ell_i$. A full binary tree of depth $\ell_{\max}$ has $2^{\ell_{\max}}$ leaves. Placing a codeword of length $\ell_i$ at a node of depth $\ell_i$ consumes its $2^{\ell_{\max}-\ell_i}$ descendant leaves; prefix-freeness means these leaf sets are pairwise disjoint. Hence $\sum_{i=1}^M 2^{\ell_{\max}-\ell_i} \le 2^{\ell_{\max}} \iff \sum_{i=1}^M 2^{-\ell_i} \le 1$. Conversely, given lengths sorted $\ell_1 \le \cdots \le \ell_M$ obeying Kraft, greedily assign each codeword to the leftmost available node at depth $\ell_i$: before placing codeword $i$, the fraction of consumed leaves is $\sum_{r=1}^{i-1} 2^{-\ell_r} \le 1 - 2^{-\ell_i} < 1$, and since all earlier lengths satisfy $\ell_r \le \ell_i$, the remaining leaves group into an integer number of unallocated subtrees of size $2^{\ell_{\max}-\ell_i}$, so at least one valid node of depth $\ell_i$ is free. $\square$
*(McMillan's theorem extends the necessity $\sum 2^{-\ell_i} \le 1$ to all uniquely decodable codes.)*

**Theorem 4.1.6 (Lossless Source Coding Converse):** Any binary prefix-free (or uniquely decodable) code for $X$ with PMF $\{p_i\}_{i=1}^M$ and lengths $\{\ell_i\}$ has expected length $L = \sum_i p_i \ell_i \ge H_2(X)$ bits.
*Proof:* Using $\ln x \le x - 1$ for all $x > 0$ (equality iff $x = 1$),
$$H_2(X) - L = \sum_{i=1}^M p_i \log_2 \frac{2^{-\ell_i}}{p_i} = \frac{1}{\ln 2}\sum_{i=1}^M p_i \ln \frac{2^{-\ell_i}}{p_i} \le \frac{1}{\ln 2}\sum_{i=1}^M p_i \left(\frac{2^{-\ell_i}}{p_i} - 1\right) = \frac{1}{\ln 2}\left(\sum_{i=1}^M 2^{-\ell_i} - 1\right) \le 0,$$
where the final inequality follows from Kraft. Equality holds iff $2^{-\ell_i} = p_i$ (i.e., dyadic probabilities $\ell_i = -\log_2 p_i$). For i.i.d. $N$-blocks, $H_2(X^N) = N H_2(X) \implies \mathbb{E}[\ell(X^N)]/N \ge H_2(X)$. $\square$

### 5. Practical Source Coding: Shannon–Fano, Huffman, Interval & Arithmetic

1. **Shannon–Fano (Shannon) coding:** Set $\ell_i = \lceil \log_2(1/p_i) \rceil$. Kraft holds since $\sum_i 2^{-\lceil \log_2(1/p_i)\rceil} \le \sum_i p_i = 1$. Since $\ell_i < \log_2(1/p_i) + 1$, expected length satisfies $H_2(X) \le L < H_2(X) + 1$ bits/symbol.
2. **Huffman coding (optimal prefix-free):**
   - *Necessary optimality properties:* (i) $p_j > p_k \implies \ell_j \le \ell_k$; (ii) the two least probable symbols share maximum length and can be placed as sibling leaves (differing only in the final bit).
   - *Algorithm:* Repeatedly merge the two lowest-probability nodes into one parent node with summed probability, labeling branches `0`/`1`, until a single root remains.
   - *Bound & limitation:* Huffman minimizes $L$ over all prefix-free codes, so $H_2(X) \le L_{\mathrm{Huff}} \le L_{\mathrm{SF}} < H_2(X) + 1$. However, symbol-by-symbol coding can waste up to nearly $1$ bit/symbol (e.g., biased Bernoulli $p = 0.99$); coding $k$-symbol blocks reduces overhead to $1/k$ bits/symbol at the cost of $|\mathcal{X}|^k$ alphabet growth.
3. **Interval coding:** Partition $[0, 1)$ into disjoint intervals $[a_i, a_i + p_i)$ with $a_i = \sum_{r<i} p_r$. For interval $[a, a+p)$, find the largest dyadic interval $[j/2^\ell, (j+1)/2^\ell) \subseteq [a, a+p)$ and output the $\ell$-bit binary representation of $j$. The required length is either $\lceil\log_2(1/p)\rceil$ or $\lceil\log_2(1/p)\rceil + 1$ bits (since any interval of width $p > 2^{-k}$ contains at least one dyadic interval of width $2^{-(k+1)}$). Hence $L < H_2(X) + 2$ bits/symbol.
4. **Arithmetic coding (streaming block extension of interval coding):**
   For alphabet $\mathcal{A} = \{a_1, \ldots, a_m\}$ and known (possibly non-i.i.d.) conditional distributions $P_{X_k \mid X_1,\ldots,X_{k-1}}$, define cumulative probabilities:
   $$L_k(a_i \mid x_1^{k-1}) = \sum_{i'=1}^{i-1} P(X_k = a_{i'} \mid x_1^{k-1}), \qquad U_k(a_i \mid x_1^{k-1}) = \sum_{i'=1}^{i} P(X_k = a_{i'} \mid x_1^{k-1}).$$
   **Encoding algorithm** *(reconstructing `arithmetic-coding-encoding-algo.png`)*:
   - Initialize $l_0 = 0$, $u_0 = 1$.
   - For $k = 1, \ldots, n$, let $w_{k-1} = u_{k-1} - l_{k-1}$ and update
     $$l_k = l_{k-1} + w_{k-1}\, L_k(x_k \mid x_1^{k-1}), \qquad u_k = l_{k-1} + w_{k-1}\, U_k(x_k \mid x_1^{k-1}).$$
   - Output the $\ell$-bit binary label $j$ of the largest dyadic interval $[j/2^\ell, (j+1)/2^\ell) \subseteq [l_n, u_n)$.
   The final interval has width $u_n - l_n = P(x_1,\ldots,x_n)$, so $\ell(x^n) \le \lceil\log_2(1/P(x^n))\rceil + 1 < \log_2(1/P(x^n)) + 2$. Averaging gives $L_n < H_2(X^n) + 2$, and for i.i.d. sources:
   $$\frac{L_n}{n} < H_2(X) + \frac{2}{n} \xrightarrow{n \to \infty} H_2(X) \;\text{ bits/symbol}.$$
   *Decoding* sequentially narrows $[l_k, u_k)$ by matching the unique symbol sub-interval containing the binary codeword point $j/2^\ell$.

### Worked Example 4.1 — Huffman vs Shannon–Fano & Arithmetic Coding
**(a) 4-symbol source** $\mathcal{X} = \{a, b, c, d\}$, $P = (0.45, 0.30, 0.15, 0.10)$:
- Entropy: $H_2(X) = 1.782229$ bits ($H(X) = 1.235347$ nats).
- Shannon–Fano: $\ell_{\mathrm{SF}} = (\lceil 1.152\rceil, \lceil 1.737\rceil, \lceil 2.737\rceil, \lceil 3.322\rceil) = (2, 2, 3, 4)$; Kraft sum $= \frac{1}{4}+\frac{1}{4}+\frac{1}{8}+\frac{1}{16} = 0.6875 \le 1$; $L_{\mathrm{SF}} = 2.350000$ bits.
- Huffman: merge $(c,d) \to 0.25$; merge $(0.25, b) \to 0.55$; merge $(a, 0.55) \to 1.00$. Lengths $\ell_{\mathrm{Huff}} = (1, 2, 3, 3)$; Kraft sum $= \frac{1}{2}+\frac{1}{4}+\frac{1}{8}+\frac{1}{8} = 1.0000$; $L_{\mathrm{Huff}} = 1.800000$ bits (redundancy only $0.017771$ bits vs $0.567771$ bits for SF).

**(b) Arithmetic coding** (`3F7` L446): alphabet $\{a, b, c\}$ with $P = (0.20, 0.45, 0.35)$, cumulative ranges $a:[0, 0.20)$, $b:[0.20, 0.65)$, $c:[0.65, 1.00)$. Sequence $(b, c, a, c)$:

| Step $k$ | Symbol $x_k$ | $l_k$ | $u_k$ | Width $u_k - l_k$ |
|---:|---|---:|---:|---:|
| 1 | `b` | $0.20000000$ | $0.65000000$ | $0.45000000$ |
| 2 | `c` | $0.49250000$ | $0.65000000$ | $0.15750000$ |
| 3 | `a` | $0.49250000$ | $0.52400000$ | $0.03150000$ |
| 4 | `c` | $0.51297500$ | $0.52400000$ | $0.01102500$ |

Here $\lceil\log_2(1/0.011025)\rceil = 7$. Checking $\ell = 7$ ($2^7 = 128$): $\lceil 0.512975 \cdot 128 \rceil = 66$ and $\lfloor 0.524000 \cdot 128 \rfloor - 1 = 66$, so the unique largest dyadic sub-interval is $[66/128, 67/128) = [0.51562500, 0.52343750) \subset [0.512975, 0.524000)$. Output codeword: **`1000010`** ($7$ bits; average $1.75$ bits/symbol).

---

## `04.2` KL, Mutual Info, Pinsker's Inequality, Shannon Channel Coding & AWGN Capacity

*(Note: Neyman–Pearson Lemma, Chernoff–Stein Lemma, Fisher information, and the Cramér–Rao Lower Bound from `4F5` Ch. 1 are derived in **Chapter 03 §03.3–03.4** and are not repeated here.)*

### 1. KL Divergence, Gibbs' Inequality & Source-Coding Redundancy

For two PMFs $P, Q$ on $\mathcal{X}$, the **Kullback–Leibler (KL) divergence (relative entropy)** is
$$D_{\mathrm{KL},2}(P \| Q) = \sum_{x \in \mathcal{X}} P(x)\log_2 \frac{P(x)}{Q(x)} \;\text{ bits}, \qquad D_{\mathrm{KL}}(P \| Q) = (\ln 2)\,D_{\mathrm{KL},2}(P \| Q) \;\text{ nats},$$
with conventions $0\log(0/q) = 0$ and $p\log(p/0) = +\infty$ for $p > 0$.

**Gibbs' Inequality:** $D_{\mathrm{KL}}(P \| Q) \ge 0$ with equality iff $P = Q$.
*Proof:* Let $\mathcal{S} = \{x : P(x) > 0\}$. Using $-\ln u \ge 1 - u$ (equality iff $u = 1$),
$$D_{\mathrm{KL}}(P \| Q) = -\sum_{x \in \mathcal{S}} P(x)\ln\frac{Q(x)}{P(x)} \ge \sum_{x \in \mathcal{S}} P(x)\!\left(1 - \frac{Q(x)}{P(x)}\right) = 1 - \sum_{x \in \mathcal{S}} Q(x) \ge 1 - 1 = 0.$$
Equality requires $Q(x) = P(x)$ on $\mathcal{S}$ and $\sum_{x \in \mathcal{S}} Q(x) = 1$, hence $Q = P$. $\square$

**Mismatched source coding redundancy:** Encoding a true source $P$ with ideal code lengths $\ell_i = \log_2(1/\hat{p}_i)$ designed for an estimated PMF $\hat{P}$ yields average length
$$L = \sum_i p_i \log_2 \frac{1}{\hat{p}_i} = \sum_i p_i \log_2 \frac{1}{p_i} + \sum_i p_i \log_2 \frac{p_i}{\hat{p}_i} = H_2(P) + D_{\mathrm{KL},2}(P \| \hat{P}) \;\text{ bits/symbol}.$$

**Hypothesis testing LLR asymptotics (`3F7`):** For $H_0: X_i \stackrel{\text{i.i.d.}}{\sim} P$ vs $H_1: X_i \stackrel{\text{i.i.d.}}{\sim} Q$, the normalized log-likelihood ratio $\frac{1}{n}\log_2 \frac{Q^n(X^n)}{P^n(X^n)}$ converges in probability to $D_{\mathrm{KL},2}(Q\|P)$ under $H_1$ and to $-D_{\mathrm{KL},2}(P\|Q)$ under $H_0$ (WLLN). See Chapter 03 §03.4.2–03.4.3 for the Neyman–Pearson and Chernoff–Stein optimality proofs.

### 2. Convexity Toolkit, Pinsker's Inequality & Poisson Approximations (`4F5` Ch. 1)

**Theorem 4.2.1 (Log-Sum Inequality):** For non-negative reals $\{a_i, b_i\}_{i=1}^n$ with $A = \sum_i a_i$, $B = \sum_i b_i$,
$$\sum_{i=1}^n a_i \ln \frac{a_i}{b_i} \ge A \ln \frac{A}{B},$$
with equality iff $a_i / b_i$ is constant for all $i$.
*Proof:* Assume $b_i > 0$ (if some $b_i = 0 < a_i$, LHS $= +\infty$). Let $f(x) = x\ln x$ ($f''(x) = 1/x > 0$, strictly convex on $(0,\infty)$) and define $X = a_i/b_i$ with probability $b_i/B$. Jensen's inequality $f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$ gives
$$\frac{A}{B}\ln\frac{A}{B} \le \sum_{i=1}^n \frac{b_i}{B}\cdot \frac{a_i}{b_i}\ln\frac{a_i}{b_i}.$$
Multiplying by $B$ yields the claim; strict convexity gives equality iff $X$ is constant. $\square$

**Theorem 4.2.2 (Joint Convexity of KL & Concavity of Entropy):** For any $\lambda \in [0, 1]$ and PMFs $P_1, P_2, Q_1, Q_2$,
$$D_{\mathrm{KL}}(\lambda P_1 + (1-\lambda) P_2 \,\|\, \lambda Q_1 + (1-\lambda) Q_2) \le \lambda D_{\mathrm{KL}}(P_1 \| Q_1) + (1-\lambda) D_{\mathrm{KL}}(P_2 \| Q_2).$$
*Proof:* For each $x$, apply the Log-Sum Inequality to $a_1 = \lambda P_1(x), a_2 = (1-\lambda) P_2(x)$ and $b_1 = \lambda Q_1(x), b_2 = (1-\lambda) Q_2(x)$, then sum over $x \in \mathcal{X}$. Setting $Q_1 = Q_2 = U$ (uniform) and using $D_{\mathrm{KL}}(P \| U) = \ln|\mathcal{X}| - H(P)$ immediately proves that $H(P)$ is **concave** in $P$. $\square$

**Theorem 4.2.3 (KL Data Processing Inequality):** For any deterministic function $f : \mathcal{A} \to \mathcal{B}$ and PMFs $P_X, Q_X$ on $\mathcal{A}$,
$$D_{\mathrm{KL}}(P_{f(X)} \| Q_{f(X)}) \le D_{\mathrm{KL}}(P_X \| Q_X).$$
*Proof:* Partition $\mathcal{A}$ into fibers $f^{-1}(b)$ for $b \in \mathcal{B}$ and apply the Log-Sum Inequality on each fiber:
$$D_{\mathrm{KL}}(P_X \| Q_X) = \sum_{b \in \mathcal{B}} \sum_{x \in f^{-1}(b)} P_X(x)\ln\frac{P_X(x)}{Q_X(x)} \ge \sum_{b \in \mathcal{B}} P_{f(X)}(b)\ln\frac{P_{f(X)}(b)}{Q_{f(X)}(b)} = D_{\mathrm{KL}}(P_{f(X)} \| Q_{f(X)}). \quad \square$$

**Definition (Total Variation Distance):** For PMFs $P, Q$ on $\mathcal{A}$,
$$\|P - Q\|_{\mathrm{TV}} \triangleq \sum_{x \in \mathcal{A}} |P(x) - Q(x)| = 2\bigl(P(B) - Q(B)\bigr), \qquad B = \{x \in \mathcal{A} : P(x) > Q(x)\}.$$
*(Note: Some texts define $\mathrm{TV} = \frac{1}{2}\sum|P-Q|$; this textbook adopts the $L_1$ convention of `4F5`, which puts the factor $2$ on the RHS of Pinsker's inequality.)*

**Theorem 4.2.4 (Pinsker's Inequality):** For any two PMFs $P, Q$ on $\mathcal{A}$,
$$\|P - Q\|_{\mathrm{TV}}^2 \le 2\, D_{\mathrm{KL}}(P \| Q) = (2\ln 2)\, D_{\mathrm{KL},2}(P \| Q).$$
*Proof:*
1. **Bernoulli case:** Let $P = \mathrm{Bern}(p)$, $Q = \mathrm{Bern}(q)$ with $0 < q \le p < 1$ (if $p < q$, swap roles; if $q = 0$ and $p > 0$, RHS $= \infty$). Here $\|P - Q\|_{\mathrm{TV}} = 2(p - q)$, so define
   $$\Delta(p, q) \triangleq 2\left[p\ln\frac{p}{q} + (1-p)\ln\frac{1-p}{1-q}\right] - 4(p - q)^2.$$
   Note $\Delta(p, p) = 0$. Differentiating with respect to $q$:
   $$\frac{\partial \Delta}{\partial q} = 2\left(-\frac{p}{q} + \frac{1-p}{1-q}\right) + 8(p - q) = 2(p - q)\left(4 - \frac{1}{q(1-q)}\right) \le 0,$$
   since $q(1-q) \le \frac{1}{4}$ for all $q \in (0,1)$, so $4 - \frac{1}{q(1-q)} \le 0$. Integrating from $q$ to $p$ yields $\Delta(p, q) = \Delta(p, p) - \int_q^p \frac{\partial\Delta}{\partial u}\,\mathrm{d}u \ge 0$.
2. **General case:** Apply the KL Data Processing Inequality to the binary indicator $f(x) = \mathbf{1}_B(x)$ with $B = \{x : P(x) > Q(x)\}$, so $P_f = \mathrm{Bern}(P(B))$ and $Q_f = \mathrm{Bern}(Q(B))$:
   $$2\,D_{\mathrm{KL}}(P \| Q) \ge 2\,D_{\mathrm{KL}}(P_f \| Q_f) \ge \|P_f - Q_f\|_{\mathrm{TV}}^2 = \bigl(2(P(B) - Q(B))\bigr)^2 = \|P - Q\|_{\mathrm{TV}}^2. \quad \square$$

**Theorem 4.2.5 (Poisson Approximation I & II — `4F5`):** Let $S_n = \sum_{i=1}^n X_i$ where $X_i \sim \mathrm{Bern}(p_i)$ (not necessarily identically distributed) and $\lambda = \mathbb{E}[S_n] = \sum_{i=1}^n p_i$.
- **(I) Independent case:** $D_{\mathrm{KL}}(P_{S_n} \| \mathrm{Po}(\lambda)) \le \sum_{i=1}^n p_i^2$ (nats).
- **(II) General dependent case:** $D_{\mathrm{KL}}(P_{S_n} \| \mathrm{Po}(\lambda)) \le \sum_{i=1}^n p_i^2 + \sum_{i=1}^n H(X_i) - H(X_1, \ldots, X_n)$ (nats).

*Proof:* Let $Z_1, \ldots, Z_n$ be independent with $Z_i \sim \mathrm{Po}(p_i)$, so $T_n = \sum_{i=1}^n Z_i \sim \mathrm{Po}(\lambda)$. Applying the KL DPI to $f(x_1^n) = \sum_{i=1}^n x_i$:
$$D_{\mathrm{KL}}(P_{S_n} \| \mathrm{Po}(\lambda)) \le D_{\mathrm{KL}}(P_{X_1^n} \| P_{Z_1^n}) = \sum_{x_1^n} P_{X_1^n}(x_1^n)\ln\frac{P_{X_1^n}(x_1^n)}{\prod_i P_{X_i}(x_i)} + \sum_{i=1}^n D_{\mathrm{KL}}(\mathrm{Bern}(p_i) \| \mathrm{Po}(p_i)).$$
The first term equals $\sum_{i=1}^n H(X_i) - H(X_1^n) \ge 0$ (zero iff $X_i$ are mutually independent). For each $p \in [0, 1]$, using $\mathrm{Po}(p)(0) = e^{-p}$ and $\mathrm{Po}(p)(1) = p e^{-p}$:
$$D_{\mathrm{KL}}(\mathrm{Bern}(p) \| \mathrm{Po}(p)) = (1-p)\ln\frac{1-p}{e^{-p}} + p\ln\frac{p}{p e^{-p}} = (1-p)\ln(1-p) + p \le (1-p)(-p) + p = p^2,$$
since $\ln(1-p) \le -p$. Summing over $i$ completes both proofs. $\square$
*(Combined with Pinsker's inequality, $\|P_{S_n} - \mathrm{Po}(\lambda)\|_{\mathrm{TV}} \le \sqrt{2\sum p_i^2}$; taking $p_i = \lambda/n$ yields $D_{\mathrm{KL}} \le \lambda^2/n \to 0$, giving non-asymptotic Binomial-to-Poisson convergence.)*

### 3. Mutual Information & Its Properties

For discrete $(X, Y) \sim P_{XY}$, the **mutual information** (in bits) is
$$I_2(X; Y) \triangleq H_2(X) - H_2(X \mid Y).$$
- **Symmetry:** Using $H_2(X, Y) = H_2(X) + H_2(Y \mid X) = H_2(Y) + H_2(X \mid Y)$, we get $I_2(X; Y) = H_2(X) + H_2(Y) - H_2(X, Y) = H_2(Y) - H_2(Y \mid X) = I_2(Y; X)$.
- **KL form & non-negativity:**
  $$I_2(X; Y) = \sum_{x, y} P_{XY}(x, y)\log_2\frac{P_{X|Y}(x \mid y)}{P_X(x)} = \sum_{x, y} P_{XY}(x, y)\log_2\frac{P_{XY}(x, y)}{P_X(x) P_Y(y)} = D_{\mathrm{KL},2}(P_{XY} \| P_X P_Y) \ge 0,$$
  with equality iff $X \perp Y$. Consequently, **conditioning reduces entropy**: $H_2(X \mid Y) \le H_2(X)$.
- **Conditional MI & Chain Rule:** $I_2(X; Y \mid Z) = H_2(X \mid Z) - H_2(X \mid Y, Z) \ge 0$, and
  $$I_2(X_1, \ldots, X_n; Y) = \sum_{i=1}^n I_2(X_i; Y \mid X_1, \ldots, X_{i-1}).$$

### 4. Discrete Memoryless Channels, Capacity & Joint AEP

A **Discrete Memoryless Channel (DMC)** $(\mathcal{X}, P_{Y|X}, \mathcal{Y})$ satisfies $P(y_k \mid x_1^k, y_1^{k-1}) = P_{Y|X}(y_k \mid x_k)$. Its **channel capacity** (in bits/channel use) is
$$\mathcal{C} \triangleq \max_{P_X} I_2(X; Y).$$
- **Binary Symmetric Channel $\mathrm{BSC}(p)$:** $P(Y \neq X) = p$. Here $H_2(Y \mid X) = H_2(p)$ independent of $P_X$, so $I_2(X; Y) = H_2(Y) - H_2(p) \le 1 - H_2(p)$, achieved by uniform $P_X = (\frac{1}{2}, \frac{1}{2})$. Hence $\mathcal{C}_{\mathrm{BSC}} = 1 - H_2(p)$.
- **Binary Erasure Channel $\mathrm{BEC}(\varepsilon)$:** $P(Y = ? \mid X) = \varepsilon$, $P(Y = X \mid X) = 1 - \varepsilon$. With $P_X(1) = q$, $H_2(Y \mid X) = H_2(\varepsilon)$ and $H_2(Y) = H_2(\varepsilon) + (1-\varepsilon) H_2(q)$, so $I_2(X; Y) = (1-\varepsilon) H_2(q) \le 1 - \varepsilon$ (achieved at $q = \frac{1}{2}$). Hence $\mathcal{C}_{\mathrm{BEC}} = 1 - \varepsilon$.

**Definition (Joint Typical Set):** For $P_{XY}$ and $\epsilon > 0$, $A_{\epsilon, n}^{(XY)}$ is the set of pairs $(x^n, y^n) \in \mathcal{X}^n \times \mathcal{Y}^n$ such that:
$$\left|-\frac{1}{n}\log_2 P_X^n(x^n) - H_2(X)\right| < \epsilon, \quad \left|-\frac{1}{n}\log_2 P_Y^n(y^n) - H_2(Y)\right| < \epsilon, \quad \left|-\frac{1}{n}\log_2 P_{XY}^n(x^n, y^n) - H_2(X, Y)\right| < \epsilon.$$

**Theorem 4.2.6 (Joint AEP):**
1. If $(X^n, Y^n) \stackrel{\text{i.i.d.}}{\sim} P_{XY}$, then $P\bigl((X^n, Y^n) \in A_{\epsilon, n}^{(XY)}\bigr) \xrightarrow{n\to\infty} 1$. *(Apply WLLN to each of the three conditions + union bound.)*
2. $|A_{\epsilon, n}^{(XY)}| \le 2^{n(H_2(X, Y) + \epsilon)}$. *(Same sum-to-1 bound as Theorem 4.1.3(2).)*
3. If $(\tilde{X}^n, \tilde{Y}^n) \stackrel{\text{i.i.d.}}{\sim} P_X P_Y$ (independent with same marginals), then
   $$P\bigl((\tilde{X}^n, \tilde{Y}^n) \in A_{\epsilon, n}^{(XY)}\bigr) \le 2^{-n(I_2(X; Y) - 3\epsilon)}.$$
   *Proof of (3):* For any $(x^n, y^n) \in A_{\epsilon, n}^{(XY)}$, $P_X^n(x^n) \le 2^{-n(H_2(X)-\epsilon)}$ and $P_Y^n(y^n) \le 2^{-n(H_2(Y)-\epsilon)}$, so
   $$P\bigl((\tilde{X}^n, \tilde{Y}^n) \in A_{\epsilon, n}^{(XY)}\bigr) = \sum_{(x^n, y^n) \in A_{\epsilon, n}^{(XY)}} P_X^n(x^n) P_Y^n(y^n) \le 2^{n(H_2(X,Y)+\epsilon)} 2^{-n(H_2(X)-\epsilon)} 2^{-n(H_2(Y)-\epsilon)} = 2^{-n(I_2(X;Y)-3\epsilon)}. \quad \square$$

### 5. Shannon's Channel Coding Theorem (Achievability + Converse)

A $(2^{nR}, n)$ channel code has rate $R$ bits/use, encoder $W \mapsto X^n(W)$ for $W \in \{1, \ldots, 2^{nR}\}$, and decoder $Y^n \mapsto \hat{W}$, with average error $P_e = \frac{1}{2^{nR}}\sum_{w=1}^{2^{nR}} P(\hat{W} \neq w \mid W=w)$ and maximal error $\lambda_{\max} = \max_w P(\hat{W} \neq w \mid W=w)$.

**Theorem 4.2.7 (Shannon's Channel Coding Theorem):**
- **Achievability:** For any $R < \mathcal{C}$ and $\epsilon > 0$, for sufficiently large $n$ there exists a $(2^{nR}, n)$ code with $\lambda_{\max} \le \epsilon$.
- **Converse:** Any $(2^{nR}, n)$ code with $P_e \to 0$ as $n \to \infty$ must satisfy $R \le \mathcal{C}$.

*Proof of Achievability (Random Coding + Joint Typicality + Expurgation):*
1. Choose $P_X$ achieving $\mathcal{C} = \max_{P_X} I_2(X; Y)$, fix $\epsilon > 0$ and $R < \mathcal{C} - 3\epsilon$.
2. Generate a random $2^{nR} \times n$ codebook $\mathcal{B}$ with every entry drawn i.i.d. $\sim P_X$. Reveal $\mathcal{B}$ to sender and receiver.
3. **Decoder:** Given $Y^n$, declare $\hat{W} = w$ if $(X^n(w), Y^n) \in A_{\epsilon, n}^{(XY)}$ and no other $w' \neq w$ satisfies $(X^n(w'), Y^n) \in A_{\epsilon, n}^{(XY)}$; otherwise declare an error.
4. **Average error over codebooks:** By symmetry of codebook generation, $\bar{P}_e = P(\hat{W} \neq 1 \mid W = 1)$. Define $E_k = \{(X^n(k), Y^n) \in A_{\epsilon, n}^{(XY)}\}$. By the union bound:
   $$\bar{P}_e = P\!\left(E_1^c \cup \bigcup_{k=2}^{2^{nR}} E_k\right) \le P(E_1^c) + \sum_{k=2}^{2^{nR}} P(E_k).$$
   By Joint AEP (1), $P(E_1^c) \le \epsilon$ for sufficiently large $n$. For $k \neq 1$, $X^n(k)$ is independent of $Y^n$ with marginal $P_X^n$, so Joint AEP (3) gives $P(E_k) \le 2^{-n(I_2(X;Y) - 3\epsilon)}$. Thus
   $$\bar{P}_e \le \epsilon + (2^{nR} - 1) 2^{-n(\mathcal{C} - 3\epsilon)} \le \epsilon + 2^{-n(\mathcal{C} - R - 3\epsilon)} \le 2\epsilon$$
   for sufficiently large $n$ (since $\mathcal{C} - R - 3\epsilon > 0$).
5. **Derandomization & Expurgation:** Because the average over $\mathcal{B}$ is $\le 2\epsilon$, there exists at least one deterministic codebook $\mathcal{B}^*$ with average error $P_e(\mathcal{B}^*) \le 2\epsilon$. By Markov's inequality, at most half the codewords in $\mathcal{B}^*$ can have conditional error $> 4\epsilon$. Discarding the worst half leaves $2^{nR}/2$ codewords at rate $R - \frac{1}{n}$ with maximal error $\lambda_{\max} \le 4\epsilon$. Since $\epsilon > 0$ is arbitrary, any rate $R < \mathcal{C}$ is achievable. $\square$

*Supporting Lemmas for the Converse:*
1. **Mutual Information Data Processing Inequality:** If $U \to X \to Y \to V$ is a Markov chain ($U \perp V \mid X, Y$, etc.), then $I_2(U; V) \le I_2(X; Y)$.
   *Proof:* By the chain rule, $I_2(X; Y, Z) = I_2(X; Z) + I_2(X; Y \mid Z) = I_2(X; Y) + I_2(X; Z \mid Y)$. If $X \to Y \to Z$, then $I_2(X; Z \mid Y) = 0$, so $I_2(X; Z) \le I_2(X; Y)$. Applying twice to $W \to X^n \to Y^n \to \hat{W}$ gives $I_2(W; \hat{W}) \le I_2(X^n; Y^n)$. $\square$
2. **Fano's Inequality:** For any estimator $\hat{W}$ of a discrete variable $W \in \mathcal{W}$ from $Y$ with error $P_e = P(\hat{W} \neq W)$,
   $$H_2(W \mid \hat{W}) \le H_2(P_e) + P_e \log_2(|\mathcal{W}| - 1) \le 1 + P_e \log_2 |\mathcal{W}|.$$
   *Proof:* Define error indicator $E = \mathbf{1}\{\hat{W} \neq W\}$. Expand $H_2(E, W \mid \hat{W})$ two ways:
   $$H_2(W \mid \hat{W}) + \underbrace{H_2(E \mid W, \hat{W})}_{=0} = \underbrace{H_2(E \mid \hat{W})}_{\le H_2(E) = H_2(P_e)} + H_2(W \mid E, \hat{W}).$$
   When $E = 0$, $W = \hat{W}$ so $H_2(W \mid E=0, \hat{W}) = 0$; when $E = 1$, $W$ takes at most $|\mathcal{W}| - 1$ remaining values, so $H_2(W \mid E=1, \hat{W}) \le \log_2(|\mathcal{W}| - 1)$. Thus $H_2(W \mid E, \hat{W}) \le P_e \log_2(|\mathcal{W}| - 1)$. $\square$
3. **DMC Multi-letter Lemma:** For any input distribution $P_{X^n}$ through a DMC of capacity $\mathcal{C}$, $I_2(X^n; Y^n) \le n\mathcal{C}$.
   *Proof:*
   $$I_2(X^n; Y^n) = H_2(Y^n) - H_2(Y^n \mid X^n) \stackrel{\text{DMC}}{=} H_2(Y^n) - \sum_{i=1}^n H_2(Y_i \mid X_i) \le \sum_{i=1}^n \bigl(H_2(Y_i) - H_2(Y_i \mid X_i)\bigr) = \sum_{i=1}^n I_2(X_i; Y_i) \le n\mathcal{C},$$
   where the first inequality uses subadditivity $H_2(Y^n) \le \sum_i H_2(Y_i)$ (conditioning reduces entropy). $\square$

*Proof of Converse (for uniform $W \in \{1,\ldots,2^{nR}\}$):*
$$nR = H_2(W) = H_2(W \mid \hat{W}) + I_2(W; \hat{W}) \stackrel{\text{Fano}}{\le} 1 + P_e nR + I_2(W; \hat{W}) \stackrel{\text{DPI}}{\le} 1 + P_e nR + I_2(X^n; Y^n) \stackrel{\text{DMC}}{\le} 1 + P_e nR + n\mathcal{C}.$$
Rearranging gives
$$P_e \ge 1 - \frac{\mathcal{C}}{R} - \frac{1}{nR}.$$
Hence if $R > \mathcal{C}$, $P_e$ stays strictly bounded away from $0$ as $n \to \infty$. $\square$

### 6. Differential Entropy & AWGN Channel Capacity

For a continuous random variable $X$ with PDF $p(x)$, the **differential entropy** (in bits) is
$$h_2(X) \triangleq -\int_{-\infty}^{\infty} p(x)\log_2 p(x)\,\mathrm{d}x, \qquad h(X) = (\ln 2)\,h_2(X) \;\text{ nats}.$$
Unlike discrete entropy, $h_2(X)$ can be **negative** (it measures uncertainty relative to unit density, e.g., $h_2(\mathcal{U}(0, a)) = \log_2 a < 0$ for $a < 1$). Chain rules, $D_{\mathrm{KL}}(p\|q) \ge 0$, and $I_2(X; Y) = h_2(X) - h_2(X \mid Y) \ge 0$ carry over unchanged.

**Gaussian differential entropy:** For $X \sim \mathcal{N}(\mu, \sigma^2)$ with PDF $\phi(x) = (2\pi\sigma^2)^{-1/2} e^{-(x-\mu)^2/(2\sigma^2)}$,
$$h_2(X) = \frac{1}{\ln 2}\mathbb{E}\!\left[\frac{(X-\mu)^2}{2\sigma^2} + \frac{1}{2}\ln(2\pi\sigma^2)\right] = \frac{1}{\ln 2}\!\left[\frac{1}{2}\ln e + \frac{1}{2}\ln(2\pi\sigma^2)\right] = \frac{1}{2}\log_2(2\pi e \sigma^2) \;\text{ bits}.$$

**Maximum-entropy property of the Gaussian:** Among all zero-mean-or-nonzero-mean RVs $Y$ with $\mathbb{E}[Y^2] \le v$, let $G \sim \mathcal{N}(0, v)$ with density $g$. Since $\mathbb{E}_p[Y^2] \le v = \mathbb{E}_g[Y^2]$, we have $-\mathbb{E}_p[\log_2 g(Y)] = \frac{1}{2}\log_2(2\pi v) + \frac{\mathbb{E}_p[Y^2]}{2v\ln 2} \le \frac{1}{2}\log_2(2\pi e v) = h_2(G)$. Therefore,
$$0 \le D_{\mathrm{KL},2}(p \| g) = -h_2(Y) - \mathbb{E}_p[\log_2 g(Y)] \le h_2(G) - h_2(Y) \implies h_2(Y) \le \frac{1}{2}\log_2(2\pi e v),$$
with equality iff $Y \sim \mathcal{N}(0, v)$.

**Theorem 4.2.8 (AWGN Channel Capacity):** Consider the discrete-time AWGN channel $Y_k = X_k + Z_k$ with power constraint $\mathbb{E}[X^2] \le P$ and independent noise $Z_k \sim \mathcal{N}(0, \sigma_n^2)$. Since $\mathbb{E}[Y^2] = \mathbb{E}[X^2] + \sigma_n^2 \le P + \sigma_n^2$ and $h_2(Y \mid X) = h_2(Z \mid X) = h_2(Z)$:
$$I_2(X; Y) = h_2(Y) - h_2(Z) \le \frac{1}{2}\log_2\bigl(2\pi e(P + \sigma_n^2)\bigr) - \frac{1}{2}\log_2(2\pi e \sigma_n^2) = \frac{1}{2}\log_2\!\left(1 + \frac{P}{\sigma_n^2}\right) \;\text{ bits/use},$$
achieved with equality when $X \sim \mathcal{N}(0, P)$. For a real baseband channel bandlimited to $[-W, W]$ Hz (Nyquist rate $2W$ real uses/s):
$$\mathcal{C}_{\mathrm{ct}} = 2W \cdot \frac{1}{2}\log_2\!\left(1 + \frac{P}{\sigma_n^2}\right) = W\log_2\!\left(1 + \frac{P}{\sigma_n^2}\right) \;\text{ bits/s}.$$

### Worked Example 4.2 — Redundancy, Pinsker, Poisson Approx & Capacities
1. **Mismatched coding:** $P = (0.5, 0.25, 0.25)$, $\hat{P} = (0.25, 0.5, 0.25)$.
   $H_2(P) = 1.500000$ bits, $D_{\mathrm{KL},2}(P \| \hat{P}) = 0.5\log_2 2 + 0.25\log_2(0.5) + 0 = 0.250000$ bits, total $L = 1.750000$ bits.
2. **Pinsker's inequality:** $P = \mathrm{Bern}(0.7)$, $Q = \mathrm{Bern}(0.5)$.
   $\|P - Q\|_{\mathrm{TV}} = |0.7 - 0.5| + |0.3 - 0.5| = 0.400000 \implies \|P - Q\|_{\mathrm{TV}}^2 = 0.160000$.
   $D_{\mathrm{KL}}(P \| Q) = 0.7\ln(1.4) + 0.3\ln(0.6) = 0.082283$ nats ($0.118709$ bits), so $2\,D_{\mathrm{KL}}(P\|Q) = 0.164566 \ge 0.160000$.
3. **Poisson Approximation I:** $S_{10} \sim \mathrm{Bin}(10, 0.05)$ vs $\mathrm{Po}(0.5)$.
   Exact $D_{\mathrm{KL}}(\mathrm{Bin}(10, 0.05) \| \mathrm{Po}(0.5)) = 0.00066982$ nats $\le \sum p_i^2 = 0.025000$.
   Exact $\|P_{S_{10}} - \mathrm{Po}(0.5)\|_{\mathrm{TV}} = 0.02371875 \le \sqrt{2 \cdot 0.025} = 0.223607$.
4. **Channel capacities:**
   - $\mathrm{BSC}(0.11)$: $H_2(0.11) = 0.499916 \implies \mathcal{C} = 0.500084$ bits/use.
   - $\mathrm{BEC}(0.20)$: $\mathcal{C} = 0.800000$ bits/use.
   - AWGN with $\mathrm{SNR} = P/\sigma_n^2 = 10$ ($10\text{ dB}$): $\mathcal{C}_{\mathrm{dt}} = \frac{1}{2}\log_2(11) = 1.729716$ bits/use; at $W = 1\text{ MHz}$, $\mathcal{C}_{\mathrm{ct}} = 3.459432\text{ Mbps}$.

---

## `04.3` Linear Block Codes, LDPC, Belief Propagation, $\mathrm{GF}(p^k)$, Reed–Solomon & DH/RSA

*(Section-local convention matching `3F7` & `4F5`: in coding theory, message/codeword vectors $\mathbf{u}, \mathbf{c}, \mathbf{y}$ are **row vectors** so that encoding reads $\mathbf{c} = \mathbf{u}\mathbf{G}$ and parity checks read $\mathbf{c}\mathbf{H}^\top = \mathbf{0}$.)*

### 1. Linear Block Codes over $\mathrm{GF}(q)$ & Singleton Bound

A $q$-ary **$(N, K)$ linear block code (LBC)** $\mathcal{C}$ is a $K$-dimensional subspace of $\mathrm{GF}(q)^N$ containing $q^K$ codewords of length $N > K$ (rate $R = K/N$).
- **Generator matrix $\mathbf{G} \in \mathrm{GF}(q)^{K \times N}$:** rows form a basis for $\mathcal{C}$; $\mathbf{c} = \mathbf{u}\mathbf{G}$. Elementary row operations (and optional column permutations) produce the **systematic form** $\mathbf{G}_s = [\mathbf{I}_K \mid \mathbf{P}]$, where $\mathbf{P} \in \mathrm{GF}(q)^{K \times (N-K)}$, giving $\mathbf{c} = [\mathbf{u} \mid \mathbf{u}\mathbf{P}]$.
- **Parity-check matrix $\mathbf{H} \in \mathrm{GF}(q)^{(N-K) \times N}$:** rows form a basis for the $(N-K)$-dimensional **dual code** $\mathcal{C}^\perp = \{\mathbf{v} \in \mathrm{GF}(q)^N : \mathbf{c}\mathbf{v}^\top = 0\;\forall \mathbf{c} \in \mathcal{C}\}$. Thus $\mathbf{c} \in \mathcal{C} \iff \mathbf{c}\mathbf{H}^\top = \mathbf{0}$ and $\mathbf{G}\mathbf{H}^\top = \mathbf{0}_{K \times (N-K)}$.
  - *General conversion (`4F5` L770–785):* Augment $\mathbf{G}$ with $N - K$ independent non-codeword rows $\tilde{\mathbf{G}}$ to form invertible $\mathbf{M} = \begin{bmatrix}\mathbf{G} \\ \tilde{\mathbf{G}}\end{bmatrix}$, and write $\mathbf{M}^{-1} = [\tilde{\mathbf{H}}^\top \mid \mathbf{H}^\top]$. Then $\mathbf{M}\mathbf{M}^{-1} = \mathbf{I}_N$ gives $\mathbf{G}\mathbf{H}^\top = \mathbf{0}$.
  - *Systematic form:* $\mathbf{H}_s = [-\mathbf{P}^\top \mid \mathbf{I}_{N-K}]$ (over $\mathrm{GF}(2)$, $-\mathbf{P}^\top = \mathbf{P}^\top$).

**Hamming distance, decoding & weight equivalence:**
- $d(\mathbf{u}, \mathbf{v}) = |\{i : u_i \neq v_i\}|$ satisfies the triangle inequality $d(\mathbf{a}, \mathbf{b}) + d(\mathbf{b}, \mathbf{c}) \ge d(\mathbf{a}, \mathbf{c})$.
- On $\mathrm{BSC}(p)$ with $p < \frac{1}{2}$ and equiprobable codewords, $P(\mathbf{y} \mid \mathbf{c}) = (1-p)^N \bigl(\frac{p}{1-p}\bigr)^{d(\mathbf{y}, \mathbf{c})}$, so ML decoding reduces to **minimum Hamming distance decoding**.
- **Guaranteed radius:** A code with minimum distance $d_{\min} = \min_{i \neq j} d(\mathbf{c}_i, \mathbf{c}_j)$ guarantees correcting every pattern of up to $t \le \left\lfloor \frac{d_{\min} - 1}{2} \right\rfloor$ substitution errors (disjoint Hamming spheres) and recovering from up to $d_{\min} - 1$ erasures.
- **Weight equivalence:** Because $\mathcal{C}$ is closed under subtraction, $d_{\min} = w_{\min} = \min_{\mathbf{c} \in \mathcal{C} \setminus \{\mathbf{0}\}} w(\mathbf{c})$, where $w(\mathbf{c}) = d(\mathbf{0}, \mathbf{c})$. Equivalently, since $\mathbf{c}\mathbf{H}^\top = \mathbf{0} \iff \sum_{i=1}^N c_i \mathbf{h}_i^\top = \mathbf{0}$ (where $\mathbf{h}_i$ is column $i$ of $\mathbf{H}$), **$d_{\min}$ is the smallest number of linearly dependent columns of $\mathbf{H}$**.

**Theorem 4.3.1 (Singleton Bound):** For any $(N, K)$ linear code over $\mathrm{GF}(q)$,
$$d_{\min} \le N - K + 1.$$
Codes attaining equality are called **Maximum Distance Separable (MDS)**.
*Proof:* $\mathbf{H} \in \mathrm{GF}(q)^{(N-K)\times N}$ has rank $\le N - K$. Hence any $N - K + 1$ columns of $\mathbf{H}$ must be linearly dependent, so $d_{\min} \le N - K + 1$. $\square$

*(Uniformity property, `4F5` L795–798: if position $j$ is not identically zero across $\mathcal{C}$, i.e., column $j$ of $\mathbf{G}$ is non-zero, then each symbol in $\mathrm{GF}(q)$ appears exactly $q^{K-1}$ times in position $j$.)*

### 2. The MacWilliams Identity (`4F5` Ch. 3 §3.2)

For a binary $(N, K)$ code $\mathcal{C}$ with $A_k = |\{\mathbf{c} \in \mathcal{C} : w(\mathbf{c}) = k\}|$ and dual code $\mathcal{C}^\perp$ with counts $B_k$, define the **weight enumerator polynomials** $A(x) = \sum_{k=0}^N A_k x^k$ and $B(x) = \sum_{k=0}^N B_k x^k$.

**Theorem 4.3.2 (MacWilliams Identity):**
$$A(x) = \frac{(1+x)^N}{2^{N-K}}\, B\!\left(\frac{1-x}{1+x}\right).$$
*Probabilistic Proof:* Draw $\mathbf{x} = (X_1, \ldots, X_N)$ with $X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(p)$, $p \in (0, \frac{1}{2})$. The probability that $\mathbf{x} \in \mathcal{C}$ is
$$P(\mathbf{x} \in \mathcal{C}) = \sum_{k=0}^N A_k p^k (1-p)^{N-k} = (1-p)^N A\!\left(\frac{p}{1-p}\right).$$
Now let $\mathbf{s} = \mathbf{x}\mathbf{H}^\top \in \mathrm{GF}(2)^{N-K}$ be the syndrome. Every dual codeword has a unique representation $\mathbf{c}_\perp = \sum_{i=1}^{N-K} \lambda_i \mathbf{r}_i$ ($\boldsymbol{\lambda} \in \{0,1\}^{N-K}$, where $\mathbf{r}_i$ is row $i$ of $\mathbf{H}$), so $\mathbf{x}\mathbf{c}_\perp^\top = \sum_{i=1}^{N-K} \lambda_i s_i \pmod 2$.
- If $\mathbf{x} \in \mathcal{C}$, then $\mathbf{s} = \mathbf{0}$, so $\mathbf{x}\mathbf{c}_\perp^\top = 0$ for all $2^{N-K}$ dual codewords.
- If $\mathbf{x} \notin \mathcal{C}$, then at least one $s_j = 1$; pairing $\boldsymbol{\lambda}$ with $\boldsymbol{\lambda} \oplus \mathbf{e}_j$ shows $\mathbf{x}\mathbf{c}_\perp^\top = 1$ for **exactly half** ($2^{N-K-1}$) of the dual codewords.

Taking expectation of $\sum_{\mathbf{c}_\perp \in \mathcal{C}^\perp} \mathbf{1}\{\mathbf{x}\mathbf{c}_\perp^\top = 1\}$ therefore yields
$$2^{N-K-1}\bigl(1 - P(\mathbf{x} \in \mathcal{C})\bigr) = \sum_{\mathbf{c}_\perp \in \mathcal{C}^\perp} P(\mathbf{x}\mathbf{c}_\perp^\top = 1).$$
For a fixed dual codeword of weight $w$, $\mathbf{x}\mathbf{c}_\perp^\top = 1$ iff an odd number of its $w$ support positions equal $1$ in $\mathbf{x}$. By the odd-parity identity $P(\text{odd}) = \frac{1}{2} - \frac{1}{2}(1-2p)^w$ (from expanding $[(1-p)-p]^w = P(\text{even}) - P(\text{odd})$),
$$1 - P(\mathbf{x} \in \mathcal{C}) = \frac{1}{2^{N-K}} \sum_{\mathbf{c}_\perp \in \mathcal{C}^\perp} \bigl(1 - (1-2p)^{w(\mathbf{c}_\perp)}\bigr) = 1 - \frac{1}{2^{N-K}} B(1-2p).$$
Thus $(1-p)^N A\!\left(\frac{p}{1-p}\right) = \frac{1}{2^{N-K}} B(1-2p)$. Substituting $x = \frac{p}{1-p}$ (so $1 - p = \frac{1}{1+x}$ and $1 - 2p = \frac{1-x}{1+x}$) yields the identity (valid for all $x$ as a polynomial identity). $\square$

### 3. LDPC Codes & BEC Density Evolution (`3F7`)

A **Low-Density Parity-Check (LDPC)** code is a binary $(n, k)$ linear code defined by a sparse parity-check matrix $\mathbf{H} \in \mathrm{GF}(2)^{(n-k)\times n}$, represented as a bipartite **factor graph** between $n$ variable nodes ($v_1,\ldots,v_n$) and $n-k$ check nodes ($c_1,\ldots,c_{n-k}$), with edge $(v_j, c_i)$ iff $H_{ij} = 1$.

**Degree distributions & design rate:**
- *Regular $(d_v, d_c)$-LDPC:* Every variable node has degree $d_v$ and every check node has degree $d_c$. Counting edges gives $d_v n = d_c(n-k)$, so **design rate** $R_{\mathrm{des}} = 1 - d_v/d_c$ (true rate if rows of $\mathbf{H}$ are linearly independent).
- *Irregular LDPC:* Let $L_i, R_j$ be the fractions of variable/check *nodes* of degree $i, j$ ($L(x) = \sum L_i x^i$, $R(x) = \sum R_j x^j$), and let $\lambda_i, \rho_j$ be the fractions of *edges* incident to variable/check nodes of degree $i, j$:
  $$\lambda(x) = \sum_{i=1}^{d_{v,\max}} \lambda_i x^{i-1}, \qquad \rho(x) = \sum_{j=1}^{d_{c,\max}} \rho_j x^{j-1}.$$
  Average degrees satisfy $\bar{d}_v = L'(1) = \left(\int_0^1 \lambda(x)\,\mathrm{d}x\right)^{-1}$ and $\bar{d}_c = R'(1) = \left(\int_0^1 \rho(x)\,\mathrm{d}x\right)^{-1}$, giving
  $$R_{\mathrm{des}} = 1 - \frac{\bar{d}_v}{\bar{d}_c} = 1 - \frac{\int_0^1 \rho(x)\,\mathrm{d}x}{\int_0^1 \lambda(x)\,\mathrm{d}x}.$$

**Iterative peeling / message passing on $\mathrm{BEC}(\varepsilon)$:** Full Gaussian elimination solves erased bits in $\mathcal{O}(n^3)$; sparse message passing takes $\mathcal{O}(\#\text{edges} \times \#\text{iters})$:
- At $t = 0$: $m_{vc}^{(0)} = y_v \in \{0, 1, ?\}$ and $m_{cv}^{(0)} = ?$.
- Check-to-variable: $m_{cv}^{(t)}$ is `?` if any other incoming $m_{v'c}^{(t)} = ?$; otherwise it is the mod-2 sum $\bigoplus_{v' \in \mathcal{N}(c)\setminus\{v\}} m_{v'c}^{(t)}$.
- Variable-to-check: $m_{vc}^{(t)}$ is `?` if $y_v = ?$ **and** all other incoming $m_{c'v}^{(t-1)} = ?$; otherwise it equals the known bit value.

**Density Evolution (tree / independence assumption):** Let $p_t = P(m_{vc}^{(t)} = ?)$ and $q_t = P(m_{cv}^{(t)} = ?)$ (initialized $p_0 = \varepsilon$, $q_0 = 1$). Under the locally tree-like assumption:
- Regular $(d_v, d_c)$:
  $$p_t = \varepsilon\, q_{t-1}^{d_v - 1}, \qquad q_t = 1 - (1 - p_t)^{d_c - 1} \implies p_t = \varepsilon\bigl(1 - (1 - p_{t-1})^{d_c - 1}\bigr)^{d_v - 1}.$$
- Irregular $(\lambda, \rho)$: averaging over a uniformly random edge,
  $$p_t = \varepsilon\sum_i \lambda_i q_{t-1}^{i-1} = \varepsilon\,\lambda(q_{t-1}), \qquad q_t = 1 - \sum_j \rho_j (1 - p_t)^{j-1} = 1 - \rho(1 - p_t),$$
  yielding the **Density Evolution recursion** (with $p_0 = \varepsilon$):
  $$p_t = \varepsilon\,\lambda\bigl(1 - \rho(1 - p_{t-1})\bigr).$$
The **BP threshold** $\varepsilon^{\mathrm{MP}}$ is the supremum of $\varepsilon$ for which $p_t \to 0$ as $t \to \infty$; the design goal is $\varepsilon^{\mathrm{MP}} \to \varepsilon^* = 1 - R$ (Shannon limit).

### 4. Sum–Product Belief Propagation (Probability & LLR Domains)

For general binary-input memoryless channels, exact block-MAP ($\arg\max_{\mathbf{c}\in\mathcal{C}} P(\mathbf{c}\mid\mathbf{y})$) and bit-MAP ($\arg\max_{c_j} P(c_j\mid\mathbf{y})$) are intractable. **Belief Propagation (BP)** approximates bit APPs by passing extrinsic beliefs (assuming independent incoming messages):

- **Even-Ones Lemma (by induction):** For $M$ independent bits $b_1, \ldots, b_M$ with $P(b_k = 1) = p_k$,
  $$P\!\left(\sum_{k=1}^M b_k \equiv 0 \pmod 2\right) = \frac{1}{2} + \frac{1}{2}\prod_{k=1}^M (1 - 2 p_k).$$
  *Proof:* Base case $M = 1$: $\frac{1}{2} + \frac{1}{2}(1 - 2p_1) = 1 - p_1$. Inductive step: $\bigl(\sum_{k=1}^{M+1} b_k\bigr)$ is even iff either the first $M$ are even and $b_{M+1} = 0$, or the first $M$ are odd and $b_{M+1} = 1$:
  $$q_M(1 - p_{M+1}) + (1 - q_M) p_{M+1} = \frac{1}{2} + \left(q_M - \frac{1}{2}\right)(1 - 2 p_{M+1}) = \frac{1}{2} + \frac{1}{2}\prod_{k=1}^{M+1}(1 - 2p_k). \quad \square$$

- **Probability-domain BP:** Initialize $m_{ji}(0) = P(c_j = 0 \mid y_j)$. Then iterate:
  $$m_{ij}(0) = \frac{1}{2} + \frac{1}{2}\prod_{j' \in \mathcal{N}(i)\setminus\{j\}}\bigl(1 - 2 m_{j'i}(1)\bigr), \qquad m_{ji}(0) = \frac{P(c_j=0\mid y_j)\prod_{i' \in \mathcal{N}(j)\setminus\{i\}} m_{i'j}(0)}{P(c_j=0\mid y_j)\prod_{i' \in \mathcal{N}(j)\setminus\{i\}} m_{i'j}(0) + P(c_j=1\mid y_j)\prod_{i' \in \mathcal{N}(j)\setminus\{i\}} m_{i'j}(1)},$$
  with $m_{ij}(1) = 1 - m_{ij}(0)$ and $m_{ji}(1) = 1 - m_{ji}(0)$.

- **Channel APPs & LLRs** (uniform prior $P(c_j = 0) = \frac{1}{2}$; $L(y_j) \triangleq \ln \frac{P(c_j=0\mid y_j)}{P(c_j=1\mid y_j)}$):
  1. $\mathrm{BEC}(\varepsilon)$: $P(c_j=0\mid y_j) \in \{1, 0, \frac{1}{2}\}$ for $y_j \in \{0, 1, ?\} \implies L(y_j) \in \{+\infty, -\infty, 0\}$.
  2. $\mathrm{BSC}(p)$: $P(c_j=0\mid y_j) = 1-p$ ($y_j=0$), $p$ ($y_j=1$) $\implies L(y_j) = (1 - 2y_j)\ln\frac{1-p}{p}$.
  3. **B-AWGN** ($c_j = 0 \mapsto X_j = +1$, $c_j = 1 \mapsto X_j = -1$, $Y_j = X_j + Z_j$, $Z_j \sim \mathcal{N}(0, \sigma_n^2)$):
     $$P(c_j = 0 \mid y_j) = \frac{\frac{1}{\sqrt{2\pi\sigma_n^2}} e^{-(y_j-1)^2/(2\sigma_n^2)}}{\frac{1}{\sqrt{2\pi\sigma_n^2}} e^{-(y_j-1)^2/(2\sigma_n^2)} + \frac{1}{\sqrt{2\pi\sigma_n^2}} e^{-(y_j+1)^2/(2\sigma_n^2)}} = \frac{1}{1 + e^{-2y_j/\sigma_n^2}} \implies L(y_j) = \frac{2y_j}{\sigma_n^2}.$$

- **LLR-domain BP** *(reconstructing `llr-message-passing.png`)*: Let $L_{ji} = \ln\frac{m_{ji}(0)}{m_{ji}(1)}$ and $L_{ij} = \ln\frac{m_{ij}(0)}{m_{ij}(1)}$. Since $1 - 2m_{j'i}(1) = \frac{m_{j'i}(0) - m_{j'i}(1)}{m_{j'i}(0) + m_{j'i}(1)} = \tanh\!\left(\frac{L_{j'i}}{2}\right)$ and $1 - 2m_{ij}(1) = \tanh\!\left(\frac{L_{ij}}{2}\right)$:
  $$L_{ji} = L(y_j) + \sum_{i' \in \mathcal{N}(j)\setminus\{i\}} L_{i'j}, \qquad L_{ij} = 2\operatorname{artanh}\!\left(\prod_{j' \in \mathcal{N}(i)\setminus\{j\}} \tanh\!\left(\frac{L_{j'i}}{2}\right)\right).$$
  At termination, compute $L_j = L(y_j) + \sum_{i' \in \mathcal{N}(j)} L_{i'j}$ and decide $\hat{c}_j = 0$ if $L_j \ge 0$, else $1$. The **min-sum approximation** simplifies the check update to $L_{ij} \approx \left(\prod_{j'\backslash j} \operatorname{sgn}(L_{j'i})\right) \min_{j'\backslash j} |L_{j'i}|$.

### 5. Galois Extension Fields $\mathrm{GF}(p^k)$, Finite-Field DFT & Reed–Solomon Codes (`4F5`)

**Extension field $\mathrm{GF}(q)$ with $q = p^k$:** Elements are degree-$\le (k-1)$ polynomials $a(X) = \sum_{i=0}^{k-1} a_i X^i$ with $a_i \in \mathrm{GF}(p)$. Addition is coefficient-wise mod $p$; multiplication is polynomial multiplication **modulo an irreducible polynomial $\pi(X)$ of degree $k$** over $\mathrm{GF}(p)$. If $\alpha(X)$ generates all $p^k - 1$ non-zero elements ($\operatorname{ord}(\alpha) = p^k - 1$), then $\pi(X)$ is **primitive** (typically chosen so $\alpha = X$). Multiplication reduces to table lookup:
$$\alpha^{k_a} \cdot \alpha^{k_b} = \alpha^{R_{q-1}(k_a + k_b)}.$$

**Companion matrix representation:** Writing $\mathbf{a} = [a_0, \ldots, a_{k-1}]$ as a row vector in $\mathrm{GF}(p)^k$ (with generator $\alpha = X$ and monic $\pi(X) = \pi_0 + \pi_1 X + \cdots + \pi_{k-1} X^{k-1} + X^k$), multiplication by $X$ acts via the $k \times k$ **companion matrix** $\mathbf{X}$:
$$\mathbf{X} = \begin{bmatrix} 0 & 1 & 0 & \cdots & 0 \\ 0 & 0 & 1 & \cdots & 0 \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & 0 & \cdots & 1 \\ -\pi_0 & -\pi_1 & -\pi_2 & \cdots & -\pi_{k-1} \end{bmatrix} \pmod{p}.$$
The companion matrix of $b = X^r$ is $\mathbf{B} = \mathbf{X}^r \bmod p$ (with rows $\mathbf{b}, X\mathbf{b}, \ldots, X^{k-1}\mathbf{b}$), and $\mathbf{a}\cdot\mathbf{b} = \mathbf{a}\mathbf{B} \bmod p$.

**Finite-Field DFT over $\mathrm{GF}(q)$:** When $N$ divides $q - 1$, pick $\alpha \in \mathrm{GF}(q)$ of exact order $N$. Define $[\boldsymbol{\mathcal{F}}]_{ij} = \alpha^{ij}$ and $[\boldsymbol{\mathcal{F}}^{-1}]_{ij} = \alpha^{-ij}$ ($0 \le i, j < N$):
$$\mathbf{X} = \mathbf{x}\boldsymbol{\mathcal{F}}, \qquad \mathbf{x} = \frac{1}{N^*}\mathbf{X}\boldsymbol{\mathcal{F}}^{-1}, \qquad N^* \triangleq \underbrace{1 + 1 + \cdots + 1}_{N \text{ times}} \in \mathrm{GF}(p) \setminus \{0\}.$$
*(Because $N \mid (p^k - 1)$, $p \nmid N$, so $N^* \neq 0$ always exists! Example: in $\mathrm{GF}(2^3)$ with $N = 7$, $N^* = R_2(7) = 1$.)*
- **Cyclic convolution:** $z_k = \sum_{n=0}^{N-1} x_n y_{R_N(k-n)} \iff Z_k = X_k Y_k$.
- **Shift properties:** $\tilde{x}_k = x_k \alpha^{kn} \iff \tilde{X}_m = X_{R_N(m+n)}$ (or $\tilde{x}_k = x_k \alpha^{-kn} \iff \tilde{X}_m = X_{R_N(m-n)}$); $\tilde{X}_m = X_m \alpha^{mn} \iff \tilde{x}_k = x_{R_N(k+n)}$.

**Linear complexity & Blahut's Theorem:** The **linear complexity** $\mathcal{L}(\mathbf{x})$ of an $N$-periodic sequence $\mathbf{x}$ is the length $L$ of the shortest linear recurrence $x_k = c_1 x_{k-1} + \cdots + c_L x_{k-L}$. In the unilateral $\mathcal{Z}$-transform domain, $\bar{x}(z) = \sum_{k=0}^\infty x_k z^{-k} = P(z)/C(z)$ where $C(z) = 1 - \sum_{i=1}^L c_i z^{-i}$ and $\deg P(z^{-1}) \le L - 1$. Any $2L$ consecutive entries determine $c_1, \ldots, c_L$.

**Theorem 4.3.3 (Blahut's Theorem):** Over any field supporting a length-$N$ DFT, for any $\mathbf{x}$ of Hamming weight $w(\mathbf{x})$ with periodic DFT $\tilde{\mathbf{X}}$,
$$w(\mathbf{x}) = \mathcal{L}(\mathbf{X}) \quad \text{(and dually } w(\mathbf{X}) = \mathcal{L}(\mathbf{x})\text{)}.$$
*Proof:* Using the finite-field IDFT $X_k = \sum_{n=0}^{N-1} x_n \alpha^{nk}$ (or $\frac{1}{N^*}\sum x_n \alpha^{-nk}$), the formal $\mathcal{Z}$-transform of the periodic sequence $X_k$ ($k \ge 0$) is
$$\bar{X}(z) = \sum_{k=0}^\infty \left(\sum_{n: x_n \neq 0} x_n \alpha^{nk}\right) z^{-k} = \sum_{n: x_n \neq 0} \frac{x_n}{1 - \alpha^n z^{-1}} = \frac{P(z^{-1})}{\prod_{n: x_n \neq 0}(1 - \alpha^n z^{-1})}.$$
The denominator has degree $w(\mathbf{x})$ with distinct roots $\alpha^{-n}$ (since $\alpha$ has order $N$) that cannot cancel any factor of $P$ (evaluating the numerator at $z^{-1} = \alpha^{-n_0}$ leaves $x_{n_0}\prod_{n \neq n_0}(1 - \alpha^{n-n_0}) \neq 0$), and $\deg P \le w(\mathbf{x}) - 1$. Thus the shortest recurrence has length $\mathcal{L}(\mathbf{X}) = w(\mathbf{x})$. $\square$

**Reed–Solomon (RS) Codes:** A $t$-error-correcting RS code over $\mathrm{GF}(q)$ of length $N \mid (q - 1)$ consists of all $\mathbf{c} \in \mathrm{GF}(q)^N$ whose DFT $\mathbf{C} = \mathbf{c}\boldsymbol{\mathcal{F}}$ vanishes in its first $2t = N - K$ entries: $C_0 = \cdots = C_{2t-1} = 0$.
- **Parity-check matrix $\mathbf{H}$:** first $2t$ rows of $\boldsymbol{\mathcal{F}}$ (transpose/symmetric).
- **Generator matrix $\mathbf{G}$:** last $K = N - 2t$ rows of $\boldsymbol{\mathcal{F}}^{-1}$ (row-reduced for systematic encoding).
- **MDS property:** If $\mathbf{r} = \mathbf{c} + \mathbf{e}$ with $w(\mathbf{e}) \le t$, the first $2t$ entries of $\mathbf{R} = \mathbf{C} + \mathbf{E}$ equal $E_0, \ldots, E_{2t-1}$ directly, which by Blahut have linear complexity $\mathcal{L}(\mathbf{E}) = w(\mathbf{e}) \le t$, so $2t$ consecutive values suffice to recover the entire error spectrum $\mathbf{E}$ and hence $\mathbf{e}$. Since $N - K = 2t$ and $d_{\min} = 2t + 1 = N - K + 1$, RS codes are **MDS** (attaining the Singleton Bound with equality).

### 6. Public-Key Cryptology: Diffie–Hellman & RSA (`4F5` Ch. 4)

**Attack models & principle:** Four standard models: (1) ciphertext-only, (2) known-plaintext, (3) chosen-plaintext, (4) chosen-ciphertext. **Kerckhoffs's Principle** requires security to depend only on the secret key, never on secrecy of the algorithm. Security is either *unconditional* (information-theoretic) or *computational* (relying on conjectured hard trapdoor one-way functions).

1. **Diffie–Hellman Key Exchange:** Public prime $p$ and generator $\alpha$ of $\mathbb{Z}_p^\times$ (with $p-1$ having a large prime factor). Alice picks secret $x_A$ and publishes $y_A = R_p(\alpha^{x_A})$; Bob picks secret $x_B$ and publishes $y_B = R_p(\alpha^{x_B})$. Both compute shared key $K = R_p(y_B^{x_A}) = R_p(y_A^{x_B}) = R_p(\alpha^{x_A x_B})$. Security relies on the hardness of the discrete logarithm problem.
2. **RSA Public-Key Cryptosystem:**
   - Key generation: Pick two large distinct primes $p_1, p_2$; set $m = p_1 p_2$ and $\varphi(m) = (p_1 - 1)(p_2 - 1)$. Pick public exponent $e$ with $\gcd(e, \varphi(m)) = 1$, and compute private $d = e^{-1} \bmod \varphi(m)$ via Extended Euclid. Publish $(m, e)$; keep $(p_1, p_2, \varphi(m), d)$ secret.
   - Encrypt/decrypt: $y = R_m(x^e)$, $\tilde{x} = R_m(y^d)$.

**Theorem 4.3.4 (RSA Correctness for ALL $x \in \mathbb{Z}_m$):** For every $x \in \{0, 1, \ldots, m-1\}$, $R_m(x^{ed}) = x$.
*Proof:* Since $ed \equiv 1 \pmod{\varphi(m)}$, write $ed = 1 + k(p_1 - 1)(p_2 - 1)$ for some integer $k \ge 0$. Consider $x^{ed} - x$ modulo $p_1$:
- If $p_1 \mid x$, then $x^{ed} \equiv 0 \equiv x \pmod{p_1}$.
- If $p_1 \nmid x$, then by Fermat's Little Theorem $x^{p_1 - 1} \equiv 1 \pmod{p_1}$, so
  $$x^{ed} = x \cdot \bigl(x^{p_1 - 1}\bigr)^{k(p_2 - 1)} \equiv x \cdot 1^{k(p_2 - 1)} = x \pmod{p_1}.$$
Thus $p_1 \mid (x^{ed} - x)$ for **every** $x \in \mathbb{Z}_m$. By symmetry, $p_2 \mid (x^{ed} - x)$. Since $p_1, p_2$ are distinct primes, $m = p_1 p_2 \mid (x^{ed} - x)$, hence $R_m(x^{ed}) = x$. $\square$

### Worked Example 4.3 — Hamming (7,4), MacWilliams, LDPC, $\mathrm{GF}(2^3)$, RS & RSA
1. **$(7,4)$ Hamming code:** With $\mathbf{P} = \begin{bmatrix}1&1&0\\1&0&1\\0&1&1\\1&1&1\end{bmatrix}$, $\mathbf{G}_s = [\mathbf{I}_4\mid\mathbf{P}]$, $\mathbf{H}_s = [\mathbf{P}^\top\mid\mathbf{I}_3]$, we verify $\mathbf{G}_s\mathbf{H}_s^\top \equiv \mathbf{0} \pmod 2$. Enumerating all 16 codewords and 8 dual codewords gives $A(x) = 1 + 7x^3 + 7x^4 + x^7$ ($d_{\min} = 3$, corrects $t = 1$ error) and $B(x) = 1 + 7x^4$. MacWilliams check at $x = 1$: $\frac{2^7}{8} B(0) = 16 = A(1)$; at $x = \frac{1}{2}$: $\frac{(3/2)^7}{8}(1 + 7/3^4) = 2.3203125 = A(\frac{1}{2})$.
2. **Regular $(3,6)$-LDPC BEC Density Evolution:** $R_{\mathrm{des}} = 1 - \frac{3}{6} = 0.5$ ($\varepsilon^* = 0.5$). Recursion $p_t = \varepsilon(1 - (1 - p_{t-1})^5)^2$ yields threshold $\varepsilon^{\mathrm{MP}} \approx 0.429439$. At $\varepsilon = 0.40$, the first iterates are $p_0..p_8 = [0.400000, 0.340211, 0.306227, 0.281752, 0.261696, 0.243753, 0.226591, 0.209252, 0.190901] \to 0$.
3. **$\mathrm{GF}(2^3)$ modulo primitive $\pi(X) = X^3 + X + 1$** (3-bit vectors $(a_0, a_1, a_2)$):
   - Powers of $\alpha = X$: $\alpha^0 = 001$, $\alpha^1 = 010$, $\alpha^2 = 100$, $\alpha^3 = 011$, $\alpha^4 = 110$, $\alpha^5 = 111$, $\alpha^6 = 101$.
   - Companion matrix $\mathbf{X} = \begin{bmatrix}0&1&0\\0&0&1\\1&1&0\end{bmatrix}$ ($\bmod\,2$). Both polynomial and matrix multiplication confirm $\alpha^3 \cdot \alpha^5 = (011)(111) = 010 = \alpha^1$.
   - Length-$7$ RS$(7,3)$ ($t = 2$, $d_{\min} = 5$, $N^* = 1$): spectrum $\mathbf{C} = (0,0,0,0,\alpha^0,\alpha^1,\alpha^2)$ inverse-DFTs to codeword $\mathbf{c} = (111, 011, 100, 010, 110, 101, 001)$ of weight $7$, with $\mathbf{c}\boldsymbol{\mathcal{F}} = \mathbf{C}$.
4. **Toy RSA:** $p_1 = 61, p_2 = 53 \implies m = 3233, \varphi(m) = 3120$. Pick $e = 17 \implies d = 2753$ ($17 \cdot 2753 = 46801 = 15\cdot 3120 + 1$).
   - Coprime message $x = 65$: $y = 65^{17} \bmod 3233 = 2790 \implies 2790^{2753} \bmod 3233 = 65$.
   - Non-coprime message $x = 122 = 2\cdot 61$ ($\gcd(122, 3233) = 61$): $y = 122^{17} \bmod 3233 = 1830 \implies 1830^{2753} \bmod 3233 = 122$.

---

## `04.4` 1D Discrete Systems, DFT/Cooley–Tukey FFT, Butterworth/FIR Filters & Wiener/Matched Filters

### 1. Discrete-Time LTI Systems, BIBO Stability, FVT & Nyquist Criterion (`3F1`)

A causal discrete-time LTI system obeys the difference equation $y_k + \sum_{i=1}^n a_i y_{k-i} = \sum_{r=0}^m b_r x_{k-r}$ (zero initial conditions), giving rational transfer function
$$G(z) = \frac{Y(z)}{X(z)} = \frac{b(z)}{a(z)} = \frac{b_0 + b_1 z^{-1} + \cdots + b_m z^{-m}}{1 + a_1 z^{-1} + \cdots + a_n z^{-n}}$$
with $\ell = \max(m, n)$ poles and zeros (in positive powers of $z$). **FIR** systems have $a_1 = \cdots = a_n = 0$ (all poles at $z = 0$); **IIR** systems have feedback ($a_i \neq 0$).

**Theorem 4.4.1 (Three-Way BIBO Stability Equivalence):** For a coprime rational causal system $G(z) = b(z)/a(z)$ with impulse response $\{g_k\}_{k \ge 0}$, the following are equivalent:
1. $G$ is **BIBO stable** (every bounded input $|u_k| < M$ produces a bounded output $|y_k| < B$);
2. All poles $p_i$ of $G(z)$ satisfy $|p_i| < 1$ (strictly inside the unit circle);
3. $\sum_{k=0}^\infty |g_k| < \infty$.

*Proof:*
- $(1) \Rightarrow (2)$ (contrapositive): If $|p_i| > 1$, the partial-fraction mode $\alpha_i p_i^k$ is unbounded, so the bounded impulse $\delta_k$ gives unbounded output. If $|p_i| = 1$ (say $p_i = e^{j\theta_0}$, simple pole), extract $G(z) = \frac{\alpha_i}{1 - e^{j\theta_0} z^{-1}} + \tilde{G}(z)$ and apply the bounded input $u_k = \alpha_i e^{j\theta_0 (k-1)}$ ($k \ge 1$), whose transform is $U(z) = \frac{\alpha_i z^{-1}}{1 - e^{j\theta_0} z^{-1}}$. The output contains $\frac{\alpha_i^2 z^{-1}}{(1 - e^{j\theta_0} z^{-1})^2} \xleftrightarrow{\mathcal{Z}^{-1}} k\alpha_i^2 e^{j\theta_0(k-1)}$, whose magnitude grows unboundedly with $k$. (For multiplicity $l \ge 2$ on $|p_i| = 1$, $\delta_k$ itself grows as $k^{l-1}$.)
- $(2) \Rightarrow (3)$: Write the partial-fraction expansion (including polynomial quotient $Q(z^{-1})$ if $m \ge n$, which contributes finitely many terms to $\sum|g_k|$):
  $$G(z) = Q(z^{-1}) + \sum_{i=1}^r \sum_{l=1}^{n_i} \frac{A_{il}}{(1 - p_i z^{-1})^l}.$$
  Since $|p_i| < 1$, applying the negative-binomial $z$-transform identity from §04.0 gives
  $$\sum_{k=0}^\infty |g_k| \le \sum_{q} |c_q| + \sum_{i=1}^r \sum_{l=1}^{n_i} |A_{il}| \sum_{k=0}^\infty \frac{(k+l-1)!}{k!(l-1)!}|p_i|^k = \sum_{q} |c_q| + \sum_{i=1}^r \sum_{l=1}^{n_i} \frac{|A_{il}|}{(1 - |p_i|)^l} < \infty.$$
- $(3) \Rightarrow (1)$: If $|u_k| < M$ for all $k$, then $|y_k| = \left|\sum_{i=0}^k g_i u_{k-i}\right| \le M \sum_{i=0}^\infty |g_i| < \infty$. $\square$

**Theorem 4.4.2 (Final Value Theorem):** If all poles of $(z - 1)Y(z)$ lie strictly inside the unit circle (i.e., $Y(z)$ has all poles in $|z| < 1$ except possibly a simple pole at $z = 1$), then
$$\lim_{k \to \infty} y_k = \lim_{z \to 1} (z - 1) Y(z).$$
*Proof:* Expand $Y(z) = \frac{\alpha_0}{1 - z^{-1}} + \sum_i \frac{\alpha_i}{1 - p_i z^{-1}}$ with $|p_i| < 1$ (higher multiplicities vanish identically as $k^{l-1} p_i^k \to 0$). Then $\lim_{k\to\infty} y_k = \alpha_0 = \lim_{z\to 1} (z\alpha_0 + (z-1)\sum_i \frac{\alpha_i}{1 - p_i z^{-1}})$. $\square$

**Bode Pole–Zero Geometry:** Factoring $G(z) = c \prod_{k=1}^m (z - z_k) / \prod_{k=1}^n (z - p_k)$ gives
$$|G(e^{j\Omega})|_{\mathrm{dB}} = 20\log_{10}|c| + 20\sum_{k=1}^m \log_{10}|e^{j\Omega} - z_k| - 20\sum_{k=1}^n \log_{10}|e^{j\Omega} - p_k|, \qquad \angle G(e^{j\Omega}) = \angle c + \sum_{k=1}^m \angle(e^{j\Omega}-z_k) - \sum_{k=1}^n \angle(e^{j\Omega}-p_k).$$

**Theorem 4.4.3 (Discrete-Time Nyquist Stability Criterion — 7 Steps):** For unity negative feedback with forward gain $K$ and causal open-loop plant $G(z) = b(z)/a(z)$ ($\ell = \max(m, n)$, $K \neq -1/b_0$):
1. Zeros of $F(z) = 1 + KG(z) = \frac{a(z) + Kb(z)}{a(z)}$ are closed-loop poles; poles of $F(z)$ are open-loop poles.
2. Since $K \neq -1/b_0$, $\deg(a(z) + Kb(z)) = \deg(a(z)) = \ell$, so $N_{cp,i} + N_{cp,o} = N_{op,i} + N_{op,o} = \ell$ (counting unit-circle poles as "inside" via infinitesimal outward indentation).
3. By the Argument Principle (§04.0), the counterclockwise encirclements of the origin by $1 + KG(e^{j\Omega})$ as $\Omega$ increases from $-\pi$ to $\pi$ is $\mathcal{C} = N_{cp,i} - N_{op,i}$.
4. Substituting pole counts yields $\mathcal{C} = (\ell - N_{cp,o}) - (\ell - N_{op,o}) = N_{op,o} - N_{cp,o}$.
5. Shifting and scaling maps origin encirclements of $1 + KG(e^{j\Omega})$ to encirclements of **$-1/K$** by $G(e^{j\Omega})$.
6. Closed-loop stability requires $N_{cp,o} = 0$ (and no closed-loop poles on the unit circle, giving strict inequalities on $K$).
7. **Criterion:** The closed-loop system is stable iff the number of counterclockwise encirclements $\mathcal{C}$ of $-1/K$ by $G(e^{j\Omega})$ ($\Omega: -\pi \to \pi$) equals $N_{op,o}$, the number of open-loop poles strictly outside the unit circle. *(Note: $K = -1/b_0$ causes a degree drop yielding non-causal time advance; an open-loop pole of multiplicity $m$ on $|z|=1$ creates a clockwise arc of $m\pi$ radians at $\infty$.)*

### 2. 1D DFT, 2-Stage Cooley–Tukey FFT & Overlap-and-Save

Evaluating the DTFT at $N$ uniform frequencies $\Omega_k = \frac{2\pi k}{N}$ on a length-$N$ sequence $\{x_n\}_{n=0}^{N-1}$ gives the **DFT** and matrix form $\mathbf{X} = \mathbf{F}\mathbf{x}$:
$$X_k = \sum_{n=0}^{N-1} x_n W_N^{kn}, \qquad [\mathbf{F}]_{kn} = W_N^{kn} = e^{-j\frac{2\pi}{N}kn} \quad (0 \le k, n \le N-1).$$
- **Orthogonality & IDFT:** Using the geometric sum from §04.0, $(\mathbf{F}\mathbf{F}^H)_{k\ell} = \sum_{n=0}^{N-1} W_N^{(k-\ell)n} = N\delta_{k\ell}$. Thus $\mathbf{F}^{-1} = \frac{1}{N}\mathbf{F}^H$, giving the **IDFT**:
  $$x_n = \frac{1}{N}\sum_{k=0}^{N-1} X_k W_N^{-kn} = \frac{1}{N}\sum_{k=0}^{N-1} X_k e^{+j\frac{2\pi}{N}kn}.$$
- **Conjugate symmetry:** For real $\mathbf{x}$, $X_k = X_{N-k}^*$ (with $X_0$ and even-$N$ Nyquist bin $X_{N/2}$ purely real).
- **Circular convolution:** For $z_k = (\mathbf{x} \circledast \mathbf{y})_k = \sum_{m=0}^{N-1} x_m y_{R_N(k-m)}$, substituting $k' = R_N(k-m)$ gives
  $$Z_n = \sum_{m=0}^{N-1} x_m \sum_{k'=0}^{N-1} y_{k'} W_N^{n(k'+m)} = X_n Y_n.$$
- **Cyclic shift:** If $x'_k = x_{R_N(k+d)}$, then $X'_n = W_N^{-dn} X_n$ (using $W_N^{k'n - dn}$); dually, $X'_n = X_{R_N(n+d)} \implies x'_k = W_N^{dk} x_k$.
- **Parseval's theorem:** $\mathbf{X}^H \mathbf{Y} = \mathbf{x}^H (\mathbf{F}^H \mathbf{F})\mathbf{y} = N\,\mathbf{x}^H \mathbf{y}$, hence $\|\mathbf{x}\|_2^2 = \sum_{n=0}^{N-1}|x_n|^2 = \frac{1}{N}\sum_{k=0}^{N-1}|X_k|^2$.

**2-Stage Cooley–Tukey FFT (`3F1`):** Factor $N = ML$. Index time as $k = \ell M + s$ ($\ell \in [0,L)$, $s \in [0,M)$) and frequency as $n = mL + r$ ($r \in [0,L)$, $m \in [0,M)$). Using $W_N^{\ell m LM} = 1$, $W_N^M = W_L$, and $W_N^L = W_M$:
$$X_{mL + r} = \underbrace{\sum_{s=0}^{M-1} W_M^{sm} \underbrace{W_N^{sr}}_{\text{twiddle}} \underbrace{\sum_{\ell=0}^{L-1} x_{\ell M + s} W_L^{r\ell}}_{L\text{-pt column DFT}}}_{M\text{-pt row DFT}}.$$
Multiplication count drops from $N^2$ to $M(L^2) + ML + L(M^2) = ML(1 + M + L)$. Recursively factoring $N = 2^p$ gives the **radix-2 Cooley–Tukey FFT** in $\mathcal{O}(N\log_2 N)$ operations:
$$X_k = E_k + W_N^k O_k, \qquad X_{k + N/2} = E_k - W_N^k O_k \qquad (0 \le k < N/2),$$
where $E_k, O_k$ are the $(N/2)$-point DFTs of even- and odd-indexed samples.

**Overlap-and-Save (fast linear convolution):** To convolve a long stream $\{x_k\}_{k\ge 0}$ with a length-$(L+1)$ FIR filter $\mathbf{h} = (h_0, \ldots, h_L)$ using length-$N$ FFTs ($N \gg L$):
1. Zero-pad $\mathbf{h}' = [\mathbf{h}, 0, \ldots, 0]$ (adding **$N - L - 1$** zeros to reach length $N$); compute $\mathbf{H}' = \mathrm{FFT}_N(\mathbf{h}')$.
2. Form initial block $\mathbf{x}'_0 = [0,\ldots,0, x_0, \ldots, x_{N-L-1}]$ ($L$ leading zeros + $N-L$ new samples).
3. For block $b \ge 0$: compute $\mathbf{y}'_b = \mathrm{IFFT}_N(\mathrm{FFT}_N(\mathbf{x}'_b) \odot \mathbf{H}')$, **discard the first $L$ aliased samples**, and keep the last $N - L$ exact linear-convolution samples.
4. Advance by $N - L$ samples, reusing the last $L$ samples of $\mathbf{x}'_b$ as the prefix of $\mathbf{x}'_{b+1}$.

*(FFT resampling changes $f_s \to f_s^{\mathrm{new}}$ via ratio $N'/N$: insert zeros symmetrically around bin $N/2$ to interpolate, or delete symmetrically around $N/2$ to decimate.)*

### 3. Digital Filter Design: IIR (Butterworth/Tustin) & Windowed FIR (`3F1`)

**Continuous-to-discrete mappings** ($G(z) = G_c(s)|_{s=\psi(z)}$):
- Forward Euler: $s = \frac{z-1}{T}$ (may map stable LHP poles outside $|z| < 1$!).
- Backward Euler: $s = \frac{1 - z^{-1}}{T}$ (stability-preserving).
- **Bilinear (Tustin) transform:** $s = \frac{2}{T}\frac{z-1}{z+1}$ (or normalized $s = \frac{z-1}{z+1}$). Inverting gives $z = \frac{1 + sT/2}{1 - sT/2} = 1 + sT + \frac{(sT)^2}{2} + \mathcal{O}(T^3)$ (2nd-order match to $e^{sT}$). For $s = \lambda + j\omega$, $|z|^2 = \frac{(1+\lambda)^2 + \omega^2}{(1-\lambda)^2 + \omega^2} < 1 \iff \lambda < 0$ (exact LHP-to-unit-disk mapping). Setting $z = e^{j\Omega}$ gives **frequency warping**:
  $$\psi(e^{j\Omega}) = \frac{e^{j\Omega/2} - e^{-j\Omega/2}}{e^{j\Omega/2} + e^{-j\Omega/2}} = j\tan\!\left(\frac{\Omega}{2}\right) \implies G(e^{j\Omega}) = G_c\!\left(j\tan\frac{\Omega}{2}\right),$$
  so to place a digital critical frequency at $\Omega_c = 2\pi f_c/f_s$ **rad/sample**, pre-warp the analog prototype cutoff to $\omega_c = \tan(\Omega_c/2)$ (or $\frac{2}{T}\tan(\Omega_c/2)$ if retaining $T$).
- **Response invariance:** Impulse invariance $G(z) = \mathcal{Z}[\mathcal{L}^{-1}\{G_c(s)\}|_{t=kT}]$; step invariance $G(z) = \frac{z-1}{z}\mathcal{Z}[\mathcal{L}^{-1}\{G_c(s)/s\}|_{t=kT}]$; ramp invariance $G(z) = \frac{(z-1)^2}{Tz}\mathcal{Z}[\mathcal{L}^{-1}\{G_c(s)/s^2\}|_{t=kT}]$.

**Analog Butterworth prototype ($N$-th order):**
$$G_c(s) G_c(-s) = \frac{1}{1 + \bigl(\frac{s}{j\omega_c}\bigr)^{2N}}, \qquad \text{poles: } p_k = j\omega_c e^{j\frac{(2k+1)\pi}{2N}} \quad (k = 0, \ldots, 2N-1).$$
Keeping the $N$ strictly left-half-plane poles ($\operatorname{Re}(p_k) < 0$) and enforcing DC gain $G_c(0) = 1$ gives
$$G_c(s) = \frac{\omega_c^N}{\prod_{\operatorname{Re}(p_k) < 0} (s - p_k)}.$$
*(Band transforms from unit-cutoff prototype: LP→LP $s = \bar{s}/\omega_c$; LP→HP $s = \omega_c/\bar{s}$; LP→BP $s = \frac{\bar{s}^2 + \omega_l \omega_u}{\bar{s}(\omega_u - \omega_l)}$; LP→BS $s = \frac{\bar{s}(\omega_u - \omega_l)}{\bar{s}^2 + \omega_l \omega_u}$.)*

**FIR Window Design & Linear-Phase Proof:** The ideal lowpass filter ($|H(e^{j\Omega})| = \mathbf{1}_{|\Omega| \le \Omega_c}$) has non-causal impulse response $h_k = \frac{\sin(\Omega_c k)}{\pi k} = \frac{\Omega_c}{\pi}\operatorname{sinc}(\Omega_c k)$. Shift and multiply by a symmetric length-$(N+1)$ window ($w_k = w_{N-k}$, $0 \le k \le N$): $g_k = h_{k - N/2} w_k$. By the DTFT multiplication theorem, $G(e^{j\Omega}) = \frac{1}{2\pi}\int_{-\pi}^\pi H(e^{j\varphi}) W(e^{j(\Omega-\varphi)})\,\mathrm{d}\varphi$. For the rectangular window,
$$W_{\mathrm{rect}}(e^{j\Omega}) = \sum_{k=0}^N e^{-j\Omega k} = e^{-j\Omega N/2} \frac{\sin\bigl(\Omega(N+1)/2\bigr)}{\sin(\Omega/2)}.$$
Standard causal windows ($0 \le k \le N$):
- **Rectangular:** $w_k = 1$ (narrowest mainlobe, worst sidelobes).
- **Bartlett:** $w_k = 1 - \left|\frac{2k - N}{N}\right|$.
- **Hann (Hanning):** $w_k = 0.5 - 0.5\cos\!\left(\frac{2\pi k}{N}\right)$.
- **Hamming:** $w_k = 0.54 - 0.46\cos\!\left(\frac{2\pi k}{N}\right)$.
*(Multi-band ideal bandpass over $\Omega_1 \le |\Omega| \le \Omega_2$: $h_k = \frac{\sin(k\Omega_2) - \sin(k\Omega_1)}{\pi k}$.)*

**Linear-phase theorem:** If $g_k = g_{N-k}$ for $0 \le k \le N$, then
$$G(e^{j\Omega}) = \sum_{k=0}^N g_k e^{-j\Omega k} = e^{-j\Omega N/2}\!\left[g_{N/2}\mathbf{1}_{N\text{ even}} + \sum_{k=0}^{\lfloor (N-1)/2\rfloor} 2 g_k \cos\!\left(\Omega\!\left(\frac{N}{2} - k\right)\right)\right] = A(\Omega) e^{-j\Omega N/2},$$
where $A(\Omega) \in \mathbb{R}$ is the real amplitude response (so the phase is strictly linear up to $\pi$ sign flips where $A(\Omega)$ changes sign, giving constant group delay $N/2$ samples).

### 4. Random Processes, PSD, Wiener Filters & Matched Filter (`3F1` + `3F3`)

For a real zero-mean **WSS** process $\{X_n\}$ with autocorrelation $r_{XX}[m] = \mathbb{E}[X_n X_{n+m}]$, its **Power Spectral Density (PSD)** is the DTFT $\mathcal{S}_X(e^{j\Omega}) = \sum_{m=-\infty}^\infty r_{XX}[m] e^{-jm\Omega}$ (real, non-negative, even, $2\pi$-periodic). Passing WSS $\{X_n\}$ through a stable LTI filter $\{h_n\}$ yields $r_{XY}[k] = (h * r_{XX})[k]$, $r_{YY}[\ell] = (h_\ell * h_{-\ell} * r_{XX})[\ell]$, and $\mathcal{S}_Y(e^{j\Omega}) = |H(e^{j\Omega})|^2 \mathcal{S}_X(e^{j\Omega})$. Mean ergodicity holds iff $\frac{1}{N}\sum_{k=0}^{N-1} c_{XX}[k] \to 0$ (sufficient: $c_{XX}[0] < \infty$ and $c_{XX}[k] \to 0$).

**Continuous-time white noise PSD proof (`3F1`):** Model noise on $[-T/2, T/2]$ as rectangular pulses of width $b$, $p(t) = u(t) - u(t-b)$, weighted by i.i.d. $X_k \sim \mathcal{N}(0, 1/b)$: $X(t) = \sum_{k=-T/(2b)}^{T/(2b)-1} X_k p(t - kb)$. For $\omega \neq 0$, $P(\omega) = \frac{1 - e^{-jb\omega}}{j\omega}$, so $|P(\omega)|^2 = \frac{2 - 2\cos(b\omega)}{\omega^2}$. By independence ($\mathbb{E}[X_k X_\ell] = \frac{1}{b}\delta_{k\ell}$),
$$\mathcal{S}_{XX}(\omega) = \lim_{b \to 0} \frac{1}{T}\mathbb{E}\bigl[|X(\omega)|^2\bigr] = \lim_{b \to 0} \frac{1}{T}\cdot\frac{T}{b}\cdot\frac{1}{b}\cdot\frac{2 - 2\cos(b\omega)}{\omega^2} = \lim_{b \to 0} \frac{2 - 2(1 - \frac{b^2\omega^2}{2} + \mathcal{O}(b^4))}{b^2\omega^2} = 1.$$

**Theorem 4.4.4 (Non-Causal Infinite Discrete Wiener Filter — `3F3`):** Estimate zero-mean WSS $d_n$ from jointly WSS $x_n$ via $\hat{d}_n = \sum_{p=-\infty}^\infty h_p x_{n-p}$ minimizing MSE $J = \mathbb{E}[\epsilon_n^2]$ ($\epsilon_n = d_n - \hat{d}_n$). Setting $\frac{\partial J}{\partial h_q} = -2\mathbb{E}[\epsilon_n x_{n-q}] = 0$ yields the **Orthogonality Principle** $\mathbb{E}[\epsilon_n x_{n-q}] = 0$ ($\forall q \in \mathbb{Z}$), and hence the **Wiener–Hopf equations**:
$$\sum_{p=-\infty}^\infty h_p r_{xx}[q - p] = r_{xd}[q] \quad (\forall q \in \mathbb{Z}),$$
where $r_{xd}[q] = \mathbb{E}[x_n d_{n+q}] = \mathbb{E}[d_n x_{n-q}]$. Taking DTFTs yields
$$H(e^{j\Omega}) = \frac{\mathcal{S}_{xd}(e^{j\Omega})}{\mathcal{S}_x(e^{j\Omega})}, \qquad J_{\min} = \mathbb{E}[\epsilon_n d_n] = r_{dd}[0] - \sum_{p=-\infty}^\infty h_p r_{xd}[p] = \frac{1}{2\pi}\int_{-\pi}^\pi \bigl[\mathcal{S}_d(e^{j\Omega}) - H(e^{j\Omega})\mathcal{S}_{xd}^*(e^{j\Omega})\bigr]\,\mathrm{d}\Omega.$$
- *Special case — uncorrelated additive noise ($x_n = d_n + v_n$, $r_{dv}[k] \equiv 0$):* $\mathcal{S}_{xd} = \mathcal{S}_d$, $\mathcal{S}_x = \mathcal{S}_d + \mathcal{S}_v$, so with frequency-dependent SNR $\rho(\Omega) = \mathcal{S}_d(e^{j\Omega})/\mathcal{S}_v(e^{j\Omega})$,
  $$H(e^{j\Omega}) = \frac{\mathcal{S}_d(e^{j\Omega})}{\mathcal{S}_d(e^{j\Omega}) + \mathcal{S}_v(e^{j\Omega})} = \frac{1}{1 + 1/\rho(\Omega)} \in [0, 1], \qquad J_{\min} = \frac{1}{2\pi}\int_{-\pi}^\pi \frac{\mathcal{S}_d(e^{j\Omega})}{1 + \rho(\Omega)}\,\mathrm{d}\Omega.$$

**Causal $P$-th Order FIR Wiener Filter:** For $\hat{d}_n = \sum_{p=0}^P h_p x_{n-p}$ ($P+1$ taps), orthogonality holds for $q = 0, \ldots, P$, giving the symmetric **Toeplitz** system
$$\mathbf{R}_x \mathbf{h} = \mathbf{r}_{xd}, \qquad [\mathbf{R}_x]_{qp} = r_{xx}[q - p], \quad [\mathbf{r}_{xd}]_q = r_{xd}[q] \quad (0 \le q, p \le P),$$
solved by $\mathbf{h} = \mathbf{R}_x^{-1}\mathbf{r}_{xd}$, with minimum MSE $J_{\min} = r_{dd}[0] - \mathbf{r}_{xd}^\top \mathbf{R}_x^{-1}\mathbf{r}_{xd}$. Changing $d_n$ covers **prediction** ($d_n = u_{n+p}$), **smoothing** ($d_n = u_{n-p}$), and **deconvolution** ($x_n = (g * u)_n + v_n$, $d_n = u_n$).

**Theorem 4.4.5 (Matched Filter via Rank-1 Spectral Decomposition — `3F3`):** Detect a deterministic real vector $\mathbf{s} = [s_0, \ldots, s_{N-1}]^\top$ in zero-mean white noise $\mathbf{v}$ ($\mathbb{E}[\mathbf{v}\mathbf{v}^\top] = \sigma_v^2 \mathbf{I}_N$): $\mathbf{x} = \mathbf{s} + \mathbf{v}$. At time $n = N - 1$, an $N$-tap FIR filter $\mathbf{h}$ outputs $y_{N-1} = \sum_{m=0}^{N-1} h_m x_{N-1-m} = \mathbf{h}^\top \tilde{\mathbf{s}} + \mathbf{h}^\top \tilde{\mathbf{v}}$, where $\tilde{\mathbf{s}} = [s_{N-1}, \ldots, s_0]^\top$ is the time-reversed template. Its output SNR is
$$\mathrm{SNR}(\mathbf{h}) = \frac{|\mathbf{h}^\top \tilde{\mathbf{s}}|^2}{\mathbb{E}[|\mathbf{h}^\top \tilde{\mathbf{v}}|^2]} = \frac{\mathbf{h}^\top (\tilde{\mathbf{s}}\tilde{\mathbf{s}}^\top)\mathbf{h}}{\sigma_v^2\,\mathbf{h}^\top\mathbf{h}}.$$
*Proof:* The symmetric rank-1 matrix $\mathbf{M} = \tilde{\mathbf{s}}\tilde{\mathbf{s}}^\top$ has single non-zero eigenvalue $\lambda_0 = \|\tilde{\mathbf{s}}\|_2^2 = \|\mathbf{s}\|_2^2$ with unit eigenvector $\mathbf{e}_0 = \tilde{\mathbf{s}}/\|\tilde{\mathbf{s}}\|_2$, and eigenvalue $0$ with multiplicity $N - 1$ on $\mathbf{e}_0^\perp = \operatorname{span}\{\mathbf{e}_1, \ldots, \mathbf{e}_{N-1}\}$. Expanding $\mathbf{h} = \sum_{i=0}^{N-1} \alpha_i \mathbf{e}_i$ yields
$$\mathrm{SNR}(\mathbf{h}) = \frac{\alpha_0^2 \|\mathbf{s}\|_2^2}{\sigma_v^2 \sum_{i=0}^{N-1} \alpha_i^2} \le \frac{\|\mathbf{s}\|_2^2}{\sigma_v^2}.$$
Because SNR is scale-invariant, fixing $\|\mathbf{h}\|_2 = 1$ forces $\alpha_0 = \pm 1, \alpha_1 = \cdots = \alpha_{N-1} = 0$, giving the optimal filter and peak SNR:
$$\mathbf{h}^{\mathrm{opt}} = \frac{\tilde{\mathbf{s}}}{\|\tilde{\mathbf{s}}\|_2}, \qquad \mathrm{SNR}^{\mathrm{opt}} = \frac{\|\mathbf{s}\|_2^2}{\sigma_v^2}. \quad \square$$

### Worked Example 4.4 — DFT, Butterworth+Tustin, Wiener & Matched Filter
1. **4-point DFT** of $\mathbf{x} = (1, 2, -1, 0)^\top$:
   $\mathbf{X} = (2,\; 2 - 2j,\; -2,\; 2 + 2j)^\top$. Notice conjugate symmetry $X_1 = X_3^*$ and real $X_0, X_2$. Parseval: $\|\mathbf{x}\|_2^2 = 1 + 4 + 1 + 0 = 6.0 = \frac{1}{4}(4 + 8 + 4 + 8) = \frac{1}{4}\|\mathbf{X}\|_2^2$.
2. **2nd-order Butterworth ($N = 2$, $\omega_c = 1$) + Tustin ($s = \frac{z-1}{z+1}$, $\Omega_c = \pi/2$):**
   LHP poles $p_{1,2} = -\frac{1}{\sqrt{2}} \pm j\frac{1}{\sqrt{2}} \implies G_c(s) = \frac{1}{s^2 + \sqrt{2}s + 1}$ ($|G_c(j)|^2 = 0.5$). Substituting $s = \frac{z-1}{z+1}$:
   $$G(z) = \frac{(z+1)^2}{(2+\sqrt{2})z^2 + (2-\sqrt{2})} = \frac{0.292893 + 0.585786 z^{-1} + 0.292893 z^{-2}}{1 + 0.171573 z^{-2}}.$$
   Digital poles lie at $z_p = \pm j(\sqrt{2} - 1) \approx \pm 0.414214 j$ (strictly inside $|z| < 1$), and $|G(e^{j\pi/2})|^2 = 0.500000$ ($-3\text{ dB}$).
3. **2-tap ($P = 1$) FIR vs non-causal Wiener filter:** AR(1) signal $d_n = 0.8 d_{n-1} + w_n$ ($\sigma_w^2 = 0.36 \implies r_{dd}[k] = 0.8^{|k|}$) plus white noise $\sigma_v^2 = 1.0$.
   $\mathbf{R}_x = \begin{bmatrix}2.0 & 0.8 \\ 0.8 & 2.0\end{bmatrix}$, $\mathbf{r}_{xd} = \begin{bmatrix}1.0 \\ 0.8\end{bmatrix}$. Inverting gives $\mathbf{h} = \frac{1}{3.36}\begin{bmatrix}2.0 - 0.64 \\ 1.6 - 0.8\end{bmatrix} = \begin{bmatrix}17/42 \\ 10/42\end{bmatrix} \approx \begin{bmatrix}0.404762 \\ 0.238095\end{bmatrix}$.
   MSE drops from $1.0000$ (raw observation) to $J_{\min,\mathrm{FIR}} = 1 - \mathbf{r}_{xd}^\top\mathbf{h} = \frac{17}{42} \approx 0.404762$. By Simpson quadrature of $\frac{1}{2\pi}\int_{-\pi}^\pi \frac{\mathcal{S}_d}{1 + \mathcal{S}_d}\,\mathrm{d}\Omega$, the infinite non-causal Wiener filter achieves $J_{\min,\mathrm{nc}} = 0.300000$.
4. **Matched filter** for $\mathbf{s} = (1, 2, -1, 1)^\top$ in white noise $\sigma_v^2 = 0.5$:
   $\|\mathbf{s}\|_2^2 = 7$, $\tilde{\mathbf{s}} = (1, -1, 2, 1)^\top$, $\mathbf{h}^{\mathrm{opt}} = \frac{1}{\sqrt{7}}(1, -1, 2, 1)^\top \approx (0.377964, -0.377964, 0.755929, 0.377964)^\top$, $\mathrm{SNR}^{\mathrm{opt}} = \frac{7}{0.5} = 14.0000$ ($11.4613\text{ dB}$).

---

## `04.5` 2D Fourier Transform, 2D Nyquist/Diamond Sampling, `fftshift` & Circular Bessel FIR Windows (`4F8`)

### 1. 2D Continuous Fourier Transform & Convolution Theorem

For a continuous 2D image $g(u_1, u_2)$, the **2D FT pair** is
$$G(\omega_1, \omega_2) = \iint_{\mathbb{R}^2} g(u_1, u_2) e^{-j(\omega_1 u_1 + \omega_2 u_2)}\,\mathrm{d}u_1\,\mathrm{d}u_2, \qquad g(u_1, u_2) = \frac{1}{(2\pi)^2}\iint_{\mathbb{R}^2} G(\omega_1, \omega_2) e^{j(\omega_1 u_1 + \omega_2 u_2)}\,\mathrm{d}\omega_1\,\mathrm{d}\omega_2.$$
- **Inverse proof:** Substituting the inverse formula into the forward FT and swapping integrals yields $\frac{1}{(2\pi)^2}\iint G(\omega'_1,\omega'_2)\bigl[\iint e^{j((\omega'_1-\omega_1)u_1+(\omega'_2-\omega_2)u_2)}\,\mathrm{d}u_1\,\mathrm{d}u_2\bigr]\mathrm{d}\omega'_1\,\mathrm{d}\omega'_2 = \frac{1}{(2\pi)^2}\iint (2\pi)^2 G(\omega'_1,\omega'_2)\delta(\omega'_1-\omega_1)\delta(\omega'_2-\omega_2)\,\mathrm{d}\omega'_1\,\mathrm{d}\omega'_2 = G(\omega_1,\omega_2)$.
- **Separability:** Integrate along $u_2$ first, then along $u_1$ (two nested 1D FTs).
- **Shift properties:**
  $$g(u_1 - \mu_1, u_2 - \mu_2) \iff e^{-j(\mu_1 \omega_1 + \mu_2 \omega_2)} G(\omega_1, \omega_2), \qquad g(u_1, u_2) e^{j(\Omega_1 u_1 + \Omega_2 u_2)} \iff G(\omega_1 - \Omega_1, \omega_2 - \Omega_2).$$
- **Standard pairs:** $\delta(u_1, u_2) \iff 1$; $k \iff k(2\pi)^2 \delta(\omega_1, \omega_2)$; $e^{j(\Omega_1 u_1 + \Omega_2 u_2)} \iff (2\pi)^2 \delta(\omega_1 - \Omega_1, \omega_2 - \Omega_2)$.
- **2D LSI & Convolution Theorem:** For a linear shift-invariant system with point spread function (PSF) $h(u_1, u_2)$, $y(u_1, u_2) = (h * x)(u_1, u_2) = \iint h(u'_1, u'_2) x(u_1 - u'_1, u_2 - u'_2)\,\mathrm{d}u'_1\,\mathrm{d}u'_2$. Applying the spatial-shift property inside the 2D FT yields
  $$Y(\omega_1, \omega_2) = \iint h(u'_1, u'_2)\bigl[e^{-j(\omega_1 u'_1 + \omega_2 u'_2)} X(\omega_1, \omega_2)\bigr]\mathrm{d}u'_1\,\mathrm{d}u'_2 = H(\omega_1, \omega_2) X(\omega_1, \omega_2).$$

### 2. 2D Rectangular & Diamond Sampling (`4F8` Part 1)

**Rectangular sampling:** Multiply $g(u_1, u_2)$ by the 2D impulse comb $s(u_1, u_2) = \sum_{n_1, n_2 \in \mathbb{Z}} \delta(u_1 - n_1\Delta_1, u_2 - n_2\Delta_2)$. Its 2D Fourier series coefficients with $\Omega_i = 2\pi/\Delta_i$ are $c(p_1, p_2) = \frac{1}{\Delta_1\Delta_2}$ for all $(p_1, p_2) \in \mathbb{Z}^2$. By frequency shift, the sampled spectrum is a periodic tiling:
$$G_s(\omega_1, \omega_2) = \frac{1}{\Delta_1\Delta_2}\sum_{p_1, p_2 \in \mathbb{Z}} G(\omega_1 - p_1\Omega_1, \omega_2 - p_2\Omega_2).$$

**2D Nyquist Theorem & Sinc Reconstruction:** If $G(\omega_1, \omega_2) = 0$ outside $|\omega_1| \le \Omega_{B1}, |\omega_2| \le \Omega_{B2}$, aliasing is avoided iff $\Omega_1 = 2\pi/\Delta_1 > 2\Omega_{B1}$ and $\Omega_2 = 2\pi/\Delta_2 > 2\Omega_{B2}$. Applying the ideal box filter $H(\omega_1, \omega_2) = \Delta_1\Delta_2\,\mathbf{1}_{|\omega_1|<\pi/\Delta_1,\,|\omega_2|<\pi/\Delta_2}$ (whose inverse 2D FT is $h(u_1, u_2) = \operatorname{sinc}\!\left(\frac{\pi u_1}{\Delta_1}\right)\operatorname{sinc}\!\left(\frac{\pi u_2}{\Delta_2}\right)$) yields exact reconstruction:
$$g(u_1, u_2) = \sum_{n \in \mathbb{Z}}\sum_{m \in \mathbb{Z}} g(n\Delta_1, m\Delta_2)\,\operatorname{sinc}\!\left(\frac{\pi(u_1 - n\Delta_1)}{\Delta_1}\right)\operatorname{sinc}\!\left(\frac{\pi(u_2 - m\Delta_2)}{\Delta_2}\right).$$

**Diamond (quincunx) sampling:** Used when an image lacks simultaneous high frequencies along both axes (e.g., $|\omega_1|/\Omega_{B1} + |\omega_2|/\Omega_{B2} \le 1$). Decompose the lattice into two sub-grids of period $(2\Delta_1, 2\Delta_2)$:
$$s(u_1, u_2) = \sum_{n_1, n_2} \delta(u_1 - 2n_1\Delta_1, u_2 - 2n_2\Delta_2) + \sum_{n_1, n_2} \delta(u_1 - (2n_1+1)\Delta_1, u_2 - (2n_2+1)\Delta_2).$$
Their Fourier coefficients are $c_1(p_1, p_2) = \frac{1}{4\Delta_1\Delta_2}$ and $c_2(p_1, p_2) = \frac{1}{4\Delta_1\Delta_2} e^{-j(p_1+p_2)\pi}$. Summing produces **phase cancellation** $1 + e^{-j(p_1+p_2)\pi} = 2$ for $p_1 + p_2$ even and $0$ for $p_1 + p_2$ odd:
$$G_s(\omega_1, \omega_2) = \frac{1}{2\Delta_1\Delta_2}\sum_{\substack{p_1, p_2 \in \mathbb{Z} \\ p_1 + p_2 \text{ even}}} G\!\left(\omega_1 - p_1\frac{\Omega_1}{2},\; \omega_2 - p_2\frac{\Omega_2}{2}\right).$$
This halves the sampling density compared to rectangular sampling covering the same peak axis frequencies.

### 3. 2D DFT & Quadrant Shifting (`fftshift` / `ifftshift`)

For a finite $N_1 \times N_2$ image array $f_{n_1, n_2}$, the separable **2D DFT pair** (note the factor **`2`** in the 1D exponent, fixing `E-P0-13`) is:
$$F_{p_1, p_2} = \sum_{n_2=0}^{N_2-1}\sum_{n_1=0}^{N_1-1} f_{n_1, n_2}\, e^{-2\pi j\left(\frac{p_1 n_1}{N_1} + \frac{p_2 n_2}{N_2}\right)}, \qquad f_{n_1, n_2} = \frac{1}{N_1 N_2}\sum_{p_2=0}^{N_2-1}\sum_{p_1=0}^{N_1-1} F_{p_1, p_2}\, e^{+2\pi j\left(\frac{n_1 p_1}{N_1} + \frac{n_2 p_2}{N_2}\right)}.$$
2D Parseval equality holds identically: $\sum_{n_1, n_2}|f_{n_1, n_2}|^2 = \frac{1}{N_1 N_2}\sum_{p_1, p_2}|F_{p_1, p_2}|^2$.

**Quadrant shifting (`fftshift`) proof:** Shifting the image (or spectrum) by $(N_1/2, N_2/2)$ cyclically swaps quadrants 1↔3 and 2↔4:
$$f_{n_1 + \frac{N_1}{2},\, n_2 + \frac{N_2}{2}} = \frac{1}{N_1 N_2}\sum_{p_2=0}^{N_2-1}\sum_{p_1=0}^{N_1-1} \underbrace{\bigl(F_{p_1, p_2}\, e^{j\pi(p_1 + p_2)}\bigr)}_{(-1)^{p_1 + p_2} F_{p_1, p_2}} e^{2\pi j\left(\frac{n_1 p_1}{N_1} + \frac{n_2 p_2}{N_2}\right)}.$$
Therefore, when multiplying a `fftshift`-centered spectrum by a centered filter $H_{\mathrm{cent}}$, you **must call `ifftshift` before `ifft2`**. Omitting `ifftshift` leaves a residual $(-1)^{n_1 + n_2}$ checkerboard modulation on the spatial output (and for odd dimensions, `fftshift` ≠ `ifftshift`!).

### 4. 2D DTFT, Zero-Phase Symmetry & Circular Bessel Filters (`4F8` Part 2)

For normalized frequencies $(\omega_1, \omega_2) \in [-\pi, \pi]^2$, the **2D DTFT pair** is
$$H(\omega_1, \omega_2) = \sum_{n_1, n_2 \in \mathbb{Z}} h(n_1, n_2) e^{-j(\omega_1 n_1 + \omega_2 n_2)}, \qquad h(n_1, n_2) = \frac{1}{(2\pi)^2}\int_{-\pi}^\pi\int_{-\pi}^\pi H(\omega_1, \omega_2) e^{j(\omega_1 n_1 + \omega_2 n_2)}\,\mathrm{d}\omega_1\,\mathrm{d}\omega_2.$$

**Zero-phase filter proof:** Image phase distortion destroys edge localization. A filter is **zero-phase** iff $H(\omega_1, \omega_2) \in \mathbb{R}$, i.e., $H = H^*$:
$$\sum_{n_1, n_2} h(n_1, n_2) e^{-j(\omega_1 n_1 + \omega_2 n_2)} = \sum_{n_1, n_2} h^*(n_1, n_2) e^{+j(\omega_1 n_1 + \omega_2 n_2)} = \sum_{n_1, n_2} h^*(-n_1, -n_2) e^{-j(\omega_1 n_1 + \omega_2 n_2)} \iff h(n_1, n_2) = h^*(-n_1, -n_2).$$
For real impulse responses, this simplifies to **point symmetry** $h(n_1, n_2) = h(-n_1, -n_2)$.

**Three ideal 2D bandpass impulse responses** (normalized frequencies):
1. **Rectangular annular bandpass** ($H = H_u - H_l$, where $H_u = \mathbf{1}_{|\omega_1|<\Omega_{U1},|\omega_2|<\Omega_{U2}}$):
   $$h(n_1, n_2) = \frac{1}{\pi^2}\bigl[\Omega_{U1}\Omega_{U2}\operatorname{sinc}(\Omega_{U1} n_1)\operatorname{sinc}(\Omega_{U2} n_2) - \Omega_{L1}\Omega_{L2}\operatorname{sinc}(\Omega_{L1} n_1)\operatorname{sinc}(\Omega_{L2} n_2)\bigr].$$
2. **Separable rectangular bandpass** ($H = H_1(\omega_1) H_2(\omega_2)$):
   $$h(n_1, n_2) = \frac{1}{\pi}\bigl[\Omega_{U1}\operatorname{sinc}(\Omega_{U1} n_1) - \Omega_{L1}\operatorname{sinc}(\Omega_{L1} n_1)\bigr]\cdot\frac{1}{\pi}\bigl[\Omega_{U2}\operatorname{sinc}(\Omega_{U2} n_2) - \Omega_{L2}\operatorname{sinc}(\Omega_{L2} n_2)\bigr].$$
3. **Circularly symmetric bandpass** ($H = \mathbf{1}_{\Omega_L < \|\boldsymbol{\omega}\|_2 < \Omega_U}$): Set $\beta = \sqrt{n_1^2 + n_2^2}$, switch to polar coordinates $\omega_1 = r\cos\theta, \omega_2 = r\sin\theta$, and use $n_1\cos\theta + n_2\sin\theta = \beta\sin(\theta+\phi)$:
   $$\begin{aligned}
   h(n_1, n_2) &= \frac{1}{(2\pi)^2}\int_{\Omega_L}^{\Omega_U} r \int_{-\pi}^{\pi} e^{jr\beta\sin(\theta+\phi)}\,\mathrm{d}\theta\,\mathrm{d}r = \frac{2}{(2\pi)^2}\int_{\Omega_L}^{\Omega_U} r \underbrace{\int_0^\pi \cos(r\beta\sin\theta)\,\mathrm{d}\theta}_{\pi J_0(r\beta)}\,\mathrm{d}r \\
   &= \frac{1}{2\pi}\int_{\Omega_L}^{\Omega_U} r J_0(r\beta)\,\mathrm{d}r \stackrel{x = r\beta}{=} \frac{1}{2\pi\beta^2}\int_{\beta\Omega_L}^{\beta\Omega_U} x J_0(x)\,\mathrm{d}x = \frac{1}{2\pi\beta}\bigl[\Omega_U J_1(\beta\Omega_U) - \Omega_L J_1(\beta\Omega_L)\bigr],
   \end{aligned}$$
   with center value ($\beta \to 0$, using $J_1(x)/x \to \frac{1}{2}$): $h(0, 0) = \frac{\Omega_U^2 - \Omega_L^2}{4\pi}$. *(For lowpass, set $\Omega_L = 0$.)*

### 5. 2D FIR Window Method: Separable & Rotated Windows

Truncate an ideal zero-phase response via $h(n_1, n_2) = h_d(n_1, n_2) w(n_1, n_2)$ (zero-phase if $w$ is zero-phase). In frequency, $H = \frac{1}{(2\pi)^2} H_d \circledast W$: narrow mainlobe preserves transition sharpness; low sidelobes suppress Gibbs ripples.

- **Separable windows** $w(n_1, n_2) = w_1(n_1) w_2(n_2)$ (if $h_d$ is also separable, $h$ reduces to two 1D filters). For $|u| < U$ (zero outside):
  - Rectangular: $w(u) = 1$.
  - Cosine: $w(u) = \cos\!\left(\frac{\pi u}{2U}\right)$ *(note: `4F8` writes $\cos(\pi u/U)$, which turns negative for $|u| > U/2$ and gives $w(\pm U) = -1$; the standard raised/half-period cosine window vanishes at $|u| = U$)*.
  - Hamming: $w(u) = 0.54 + 0.46\cos\!\left(\frac{\pi u}{U}\right)$ (tapers from $1$ at $u=0$ to $0.08$ at $|u|=U$).
  - **Kaiser window:** $w(u) = I_0\!\left(\beta_K \sqrt{1 - (u/U)^2}\right) / I_0(\beta_K)$; increasing $\beta_K$ widens the mainlobe and increases sidelobe attenuation.
- **Rotated 1D windows:** $w(n_1, n_2) = w_1\!\left(\sqrt{(n_1\Delta_1)^2 + (n_2\Delta_2)^2}\right)$. The sampled spectrum $W_s(\omega_1, \omega_2) = \frac{1}{\Delta_1\Delta_2}\sum_{p_1, p_2} W(\omega_1 - p_1\Omega_1, \omega_2 - p_2\Omega_2)$ is generally **not** identical to the rotated 1D FT and can lose exact circular symmetry due to aliasing.

### Worked Example 4.5 — Circular Bessel Lowpass, Kaiser Window & Non-Square `ifftshift`
1. **Circular ideal lowpass** ($\Omega_U = \pi/2, \Omega_L = 0$):
   - Center: $h(0, 0) = \frac{(\pi/2)^2}{4\pi} = \frac{\pi}{16} = 0.19634954$.
   - $\beta = 1$: $h(\pm 1, 0) = h(0, \pm 1) = \frac{J_1(\pi/2)}{4} = 0.14170602$.
   - $\beta = \sqrt{2}$: $h(\pm 1, \pm 1) = \frac{J_1(\pi/\sqrt{2})}{4\sqrt{2}} = 0.09772651$.
   - $\beta = 2$: $h(\pm 2, 0) = h(0, \pm 2) = \frac{J_1(\pi)}{8} = 0.03557692$.
2. **Kaiser window** ($\beta_K = 4.0, U = 4$): $I_0(4.0) = 11.30192195$. Weights for $n = 0..4$: $w(0) = 1.000000$, $w(1) = 0.896404$, $w(2) = 0.633432$, $w(3) = 0.325783$, $w(4) = 0.088481$.
3. **Non-square $6 \times 4$ 2D DFT & `ifftshift`:** On a random $6 \times 4$ real array (Parseval energy $5.908191$, spatial mean $0.407342$), filtering with a centered Gaussian ($H(0,0) = 1$):
   - **With `ifftshift`:** $\max|\mathrm{Im}| = 3.37 \times 10^{-16}$, spatial mean $= 0.407342$ (exact DC preservation).
   - **Without `ifftshift` (bug):** spatial output is multiplied by $(-1)^{n_1 + n_2}$, collapsing the spatial mean from $0.407342$ to $0.000358$!

---

## Companion Lab (`L03`) — *2D FFT, Filtering & Wiener Signal Lab*

> **Source basis:** `MLMI/4F8_Image_Processing_and_Image_Coding/1_Image_Processing_part{1,2}.ipynb` (2D DFT/shift/filtering concepts) + `MPHY0030/tutorials/image_filtering/script_fft.py` (2D FFT core; full medical image filtering continues in `L31`).
> **Runtime tag:** `[RUNTIME UNVERIFIED — offline VM]` — `numpy`, `scipy`, and `matplotlib` are absent on this offline VM. All code blocks below are verified syntactically (`ast.parse` & `py_compile`) with zero deprecated NumPy 2.x/SciPy APIs, and their numerical algorithms were cross-verified via pure Python 3.12 stdlib mirrors.

### Environment & Data Setup
- Stack: Python 3.10+, `numpy >= 2.0`, `scipy >= 1.12`, `matplotlib >= 3.8`.
- **Optional dataset:** `MPHY0030/tutorials/image_filtering/data/mri_prostate.dat` (`(256, 256)` uint8 CSV). Because external data may not be staged, Milestone 2 includes a **deterministic non-square `(192, 256)` synthetic phantom** that deliberately catches `'xy'` vs `'ij'` indexing bugs masked on square images!

### Milestone 1 — 1D Radix-2 Cooley–Tukey FFT & Overlap-and-Save
- **Task:** Implement recursive `cooley_tukey_fft(x)` (radix-2, power-of-2 length) and `overlap_and_save(x, h, n_fft)` without calling `np.fft.fft` inside the recursion.
- **Expected shapes/checks:** Input `x` shape `(256,)` float64 → output `(256,)` complex128. Max error vs `np.fft.fft(x)` `< 1e-10`; Parseval residual `|sum(|x|^2) - sum(|X|^2)/N| < 1e-10`. Overlap-and-save output matches `np.convolve(x, h)[:len(x)]` to `< 1e-10`.
- **Hint:** Split into `x[0::2]` and `x[1::2]`; twiddle factor is `np.exp(-2j * np.pi * k / n)`.

### Milestone 2 — Non-Square 2D FFT Gaussian Low-Pass Filter (Fixes `E-P0-37`)
- **Task:** Fix both bugs in `MPHY0030/tutorials/image_filtering/script_fft.py`:
  1. Replace `np.meshgrid(x, y)` (default `indexing='xy'`, swaps axes on non-square images!) with `np.meshgrid(fy, fx, indexing='ij')` using centered `np.fft.fftshift(np.fft.fftfreq(...))`.
  2. Set filter DC gain $H(0, 0) = 1.0$ (do **not** divide `kernel` by `kernel.sum()` in the frequency domain — that destroys image brightness!).
  3. Call `np.fft.ifftshift` **before** `np.fft.ifft2`, take `np.real(...)`, and assert `np.max(np.abs(out.imag)) < 1e-10`.
- **Expected shapes/checks:** Input `img` shape `(192, 256)` float64 `(y, x)` → `fy` `(192,)`, `fx` `(256,)`, `H` `(192, 256)`, `filtered` `(192, 256)`. Verify `np.isclose(filtered.mean(), img.mean(), atol=1e-10)`.

### Milestone 3 — Causal FIR & Non-Causal Wiener Filter SNR Recovery
- **Task:** Generate an AR(1) process $d_n = 0.85 d_{n-1} + w_n$ ($\sigma_w^2 = 1 - 0.85^2$, length `N = 4000`) corrupted by white Gaussian noise $v_n \sim \mathcal{N}(0, 0.8^2)$. Solve the Toeplitz Wiener–Hopf system $\mathbf{R}_x \mathbf{h} = \mathbf{r}_{xd}$ (`P = 4`, 5 taps) via `scipy.linalg.solve_toeplitz` (or `np.linalg.solve`), compute empirical MSE & SNR gain (dB), and compare against the theoretical $J_{\min,\mathrm{FIR}}$ and the non-causal frequency-domain Wiener filter.
- **Expected shapes/checks:** `Rx` shape `(5, 5)` symmetric PSD Toeplitz; `h` shape `(5,)`; empirical MSE within `0.05` of theoretical `J_theo`; output SNR beats input SNR by `> 2.0 dB`.

### Standalone Verification Script (`verify_lab_03.py`)

```python
"""Standalone verification script for Lab L03 [RUNTIME UNVERIFIED — offline VM]."""

import numpy as np


def verify_lab_03(fft_fn, oas_fn, filter_2d_fn, wiener_fir_fn):
    rng = np.random.default_rng(2026)

    # Milestone 1: FFT & Parseval & Overlap-and-Save
    n = 256
    t = np.arange(n)
    x = np.sin(2.0 * np.pi * 5 * t / n) + 0.5 * np.cos(2.0 * np.pi * 31 * t / n)
    X_my = fft_fn(x)
    X_np = np.fft.fft(x)
    assert X_my.shape == (n,), f"Expected shape ({n},), got {X_my.shape}"
    assert np.max(np.abs(X_my - X_np)) < 1e-10, "FFT mismatch vs np.fft.fft"
    parseval_err = abs(np.sum(np.abs(x) ** 2) - np.sum(np.abs(X_my) ** 2) / n)
    assert parseval_err < 1e-10, f"Parseval error too large: {parseval_err}"

    h_os = np.array([0.25, 0.5, 0.25, -0.1, 0.1])
    x_os = rng.standard_normal(200)
    y_os = oas_fn(x_os, h_os, n_fft=32)
    y_ref = np.convolve(x_os, h_os)[: len(x_os)]
    assert np.max(np.abs(y_os - y_ref)) < 1e-10, "Overlap-and-save mismatch"

    # Milestone 2: Non-square 2D FFT Gaussian low-pass (E-P0-37)
    rows, cols = 192, 256
    yy, xx = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    img = (
        0.5
        + 0.3 * np.sin(2.0 * np.pi * 4 * yy / rows) * np.cos(2.0 * np.pi * 6 * xx / cols)
        + 0.1 * rng.standard_normal((rows, cols))
    )
    out, H, max_imag = filter_2d_fn(img, sigma_f=0.12)
    assert out.shape == (rows, cols) and H.shape == (rows, cols)
    assert np.isclose(H[rows // 2, cols // 2], 1.0, atol=1e-12), "DC gain must equal 1"
    assert max_imag < 1e-10, f"Residual imaginary leakage: {max_imag}"
    assert np.isclose(out.mean(), img.mean(), atol=1e-10), "DC mean not preserved"

    # Milestone 3: Causal FIR Wiener filter
    N_w, a_w, sig_v = 4000, 0.85, 0.8
    d = np.zeros(N_w)
    w = rng.normal(0.0, np.sqrt(1.0 - a_w ** 2), size=N_w)
    for k in range(1, N_w):
        d[k] = a_w * d[k - 1] + w[k]
    x_noisy = d + rng.normal(0.0, sig_v, size=N_w)
    h_w, J_theo, mse_emp, snr_gain_db = wiener_fir_fn(d, x_noisy, a_w, sig_v ** 2, order=4)
    assert h_w.shape == (5,)
    assert abs(mse_emp - J_theo) < 0.05, f"Empirical MSE {mse_emp:.4f} far from {J_theo:.4f}"
    assert snr_gain_db > 2.0, f"Expected >2 dB SNR gain, got {snr_gain_db:.2f} dB"

    print("Lab L03 verification passed:",
          f"Parseval={parseval_err:.2e}, max_imag={max_imag:.2e},",
          f"MSE={mse_emp:.4f} (theo={J_theo:.4f}), SNR gain={snr_gain_db:.2f} dB")
```

### Collapsed Reference Solutions (`L03`)

<details>
<summary>Click to reveal reference implementation (<code>[RUNTIME UNVERIFIED — offline VM]</code>)</summary>

```python
"""Reference solutions for Lab L03 [RUNTIME UNVERIFIED — offline VM]."""

import numpy as np
from scipy.linalg import solve_toeplitz


def cooley_tukey_fft(x):
    """Recursive radix-2 Cooley-Tukey 1D FFT (power-of-2 length)."""
    x = np.asarray(x, dtype=np.complex128)
    n = x.shape[0]
    if n == 1:
        return x.copy()
    if n % 2 != 0:
        raise ValueError(f"FFT length must be a power of 2, got {n}")
    even = cooley_tukey_fft(x[0::2])
    odd = cooley_tukey_fft(x[1::2])
    k = np.arange(n // 2)
    twiddle = np.exp(-2j * np.pi * k / n) * odd
    return np.concatenate([even + twiddle, even - twiddle])


def overlap_and_save(x, h, n_fft=32):
    """Fast linear convolution using overlap-and-save with FFT size n_fft."""
    x = np.asarray(x, dtype=float)
    h = np.asarray(h, dtype=float)
    L = len(h) - 1
    step = n_fft - L
    if step <= 0:
        raise ValueError("n_fft must exceed len(h) - 1")
    H = np.fft.fft(np.pad(h, (0, n_fft - len(h))))
    x_pad = np.pad(x, (L, n_fft))
    out_chunks = []
    pos = 0
    produced = 0
    while produced < len(x):
        blk = x_pad[pos : pos + n_fft]
        y_blk = np.fft.ifft(np.fft.fft(blk) * H).real
        out_chunks.append(y_blk[L:])
        pos += step
        produced += step
    return np.concatenate(out_chunks)[: len(x)]


def gaussian_lowpass_2d(img, sigma_f=0.12):
    """Non-square safe 2D FFT Gaussian low-pass filter (fixes E-P0-37)."""
    img = np.asarray(img, dtype=float)
    rows, cols = img.shape
    fy = np.fft.fftshift(np.fft.fftfreq(rows))
    fx = np.fft.fftshift(np.fft.fftfreq(cols))
    grid_y, grid_x = np.meshgrid(fy, fx, indexing="ij")
    H = np.exp(-(grid_y ** 2 + grid_x ** 2) / (2.0 * sigma_f ** 2))
    F_shift = np.fft.fftshift(np.fft.fft2(img))
    filtered_complex = np.fft.ifft2(np.fft.ifftshift(F_shift * H))
    max_imag = float(np.max(np.abs(filtered_complex.imag)))
    return filtered_complex.real, H, max_imag


def causal_fir_wiener(d, x_noisy, ar_coeff, noise_var, order=4):
    """Causal P-th order FIR Wiener filter for AR(1) signal + white noise."""
    lags = np.arange(order + 1)
    r_dd = ar_coeff ** lags
    r_xx = r_dd.copy()
    r_xx[0] += noise_var
    h = solve_toeplitz(r_xx, r_dd)
    J_theo = float(r_dd[0] - np.dot(h, r_dd))

    # Apply causal FIR filter x_n -> d_hat_n for n >= order
    d_hat = np.convolve(x_noisy, h, mode="full")[order : len(x_noisy)]
    d_eval = d[order:]
    x_eval = x_noisy[order:]
    mse_emp = float(np.mean((d_hat - d_eval) ** 2))
    sig_pow = float(np.sum(d_eval ** 2))
    snr_in = 10.0 * np.log10(sig_pow / np.sum((x_eval - d_eval) ** 2))
    snr_out = 10.0 * np.log10(sig_pow / np.sum((d_hat - d_eval) ** 2))
    return h, J_theo, mse_emp, float(snr_out - snr_in)
```

</details>

---

## `04.Q` Worked Exercises & "Watch Out!" Technical Pitfall Box

> **Watch Out! Information Theory, Coding & Signal Processing Pitfalls**
> 1. **Nats vs bits mismatch:** $H(X) = (\ln 2) H_2(X)$ and Pinsker's inequality reads $\|P-Q\|_{\mathrm{TV}}^2 \le 2\,D_{\mathrm{KL}}(P\|Q) = (2\ln 2)\,D_{\mathrm{KL},2}(P\|Q)$. Dropping $\ln 2$ silently breaks numerical bounds by $\approx 31\%$.
> 2. **Differential entropy can be negative:** Unlike discrete $H_2(X) \ge 0$, $h_2(\mathcal{N}(0, \sigma^2)) = \frac{1}{2}\log_2(2\pi e \sigma^2) < 0$ whenever $\sigma^2 < (2\pi e)^{-1} \approx 0.05855$. Never treat $h_2$ as a bit count!
> 3. **Normalized vs unnormalized `sinc`:** `3F1` and `4F8` define $\operatorname{sinc}(x) = \sin(x)/x$, whereas `np.sinc(x)` computes $\sin(\pi x)/(\pi x)$. Check the factor of $\pi$ before coding any filter tap.
> 4. **Omitting `ifftshift` after `fftshift`:** Leaves a $(-1)^{n_1+n_2}$ checkerboard phase factor across the entire spatial image, wiping out the DC mean and flipping odd-pixel signs.
> 5. **`np.meshgrid` default `'xy'` axis swap (`E-P0-37`):** For array shape `(rows, cols)`, `meshgrid(x, y)` returns `(len(y), len(x))`, which silently matches square images and crashes on non-square images. Always pass `indexing='ij'`.
> 6. **Final Value Theorem without pole check:** Applying $\lim_{z\to 1}(z-1)Y(z)$ to an unstable system (pole outside $|z| = 1$ or repeated at $z = 1$) produces a completely bogus finite number.
> 7. **Butterworth & $d_{\min}$ edge traps:** Write $G_c(s) = \omega_c^N/\prod(s - p_k)$ with $p_k$ the LHP poles (writing $s + p_k$ moves poles into the unstable RHP!). For error correction, guarantee $t \le \lfloor (d_{\min} - 1)/2 \rfloor$ (not $\lfloor d_{\min}/2 \rfloor$, which ties halfway at even $d_{\min}$).

### Q1 *(Entropy & KL Units)*
For $P = (0.8, 0.2)$ and $Q = (0.5, 0.5)$, compute $H_2(P)$, $H(P)$, $D_{\mathrm{KL},2}(P\|Q)$, and $D_{\mathrm{KL}}(P\|Q)$.

**Worked Answer:**
- $H_2(P) = -0.8\log_2 0.8 - 0.2\log_2 0.2 = 0.721928$ bits; $H(P) = (\ln 2) H_2(P) = 0.500402$ nats.
- $D_{\mathrm{KL},2}(P\|Q) = 1 - H_2(P) = 0.278072$ bits; $D_{\mathrm{KL}}(P\|Q) = (\ln 2)(0.278072) = 0.192745$ nats.

### Q2 *(Huffman Coding & Redundancy)*
Construct an optimal binary Huffman code for $P = (0.35, 0.25, 0.20, 0.12, 0.08)$ and compute its expected length, entropy, and redundancy.

**Worked Answer:**
Merge $(0.12, 0.08) \to 0.20$; merge $(0.20, 0.20) \to 0.40$; merge $(0.35, 0.25) \to 0.60$; merge $(0.60, 0.40) \to 1.00$. Optimal lengths: $\ell = (2, 2, 2, 3, 3)$ (Kraft sum $= 3\cdot\frac{1}{4} + 2\cdot\frac{1}{8} = 1$).
- $L_{\mathrm{Huff}} = 2(0.35 + 0.25 + 0.20) + 3(0.12 + 0.08) = 1.60 + 0.60 = 2.200000$ bits.
- $H_2(X) = 2.153062$ bits; redundancy $= 0.046938$ bits/symbol.

### Q3 *(Typical Set Bounds & Shannon–Hartley AWGN)*
(a) For $n = 100$, $H_2(X) = 0.8$ bits, $\epsilon = 0.05$, compute the upper bound and asymptotic lower bound on $|A_{\epsilon, n}|$.
(b) A real baseband channel has bandwidth $W = 4\text{ kHz}$. Find capacity at $\mathrm{SNR} = 31$ and the minimum SNR needed to achieve $20\text{ kbps}$.

**Worked Answer:**
(a) Upper: $2^{n(H_2+\epsilon)} = 2^{85} \approx 3.8686 \times 10^{25}$. Lower: $(1 - \epsilon) 2^{n(H_2-\epsilon)} = 0.95 \cdot 2^{75} \approx 3.5890 \times 10^{22}$.
(b) $\mathcal{C} = 4000 \log_2(1 + 31) = 4000 \cdot 5 = 20{,}000.0\text{ bps}$; minimum SNR $= 2^{20000/4000} - 1 = 31.0$.

### Q4 *(Pinsker's Inequality)*
Verify Pinsker's inequality on $P = \mathrm{Bern}(0.6)$ vs $Q = \mathrm{Bern}(0.2)$.

**Worked Answer:**
$\|P - Q\|_{\mathrm{TV}} = |0.6 - 0.2| + |0.4 - 0.8| = 0.8000 \implies \|P - Q\|_{\mathrm{TV}}^2 = 0.6400$.
$D_{\mathrm{KL}}(P\|Q) = 0.6\ln 3 + 0.4\ln(0.5) = 0.381909$ nats $\implies 2\,D_{\mathrm{KL}}(P\|Q) = 0.763817 \ge 0.6400$.

### Q5 *(Poisson Approximation I)*
Bound $D_{\mathrm{KL}}(\mathrm{Bin}(20, 0.02) \| \mathrm{Po}(0.4))$ using Theorem 4.2.5 and compare to the exact KL divergence.

**Worked Answer:**
Bound: $\sum_{i=1}^{20} p_i^2 = 20(0.02)^2 = 0.008000$ nats. Exact KL divergence: $0.00010310$ nats ($\ll 0.008000$).

### Q6 *(Irregular LDPC Rate & Density Evolution)*
An irregular LDPC ensemble has $\lambda(x) = 0.5x + 0.5x^2$ and $\rho(x) = x^5$. Find $\bar{d}_v$, $\bar{d}_c$, design rate $R_{\mathrm{des}}$, and two iterations of BEC Density Evolution at $\varepsilon = 0.40$ ($p_0 = 0.40$).

**Worked Answer:**
$\int_0^1 \lambda = \frac{1}{4} + \frac{1}{6} = \frac{5}{12} \implies \bar{d}_v = 2.4000$; $\int_0^1 \rho = \frac{1}{6} \implies \bar{d}_c = 6.0000$; $R_{\mathrm{des}} = 1 - 2.4/6 = 0.6000$.
- $q_0 = 1 - (1 - 0.40)^5 = 0.922240 \implies p_1 = 0.40(0.5 q_0 + 0.5 q_0^2) = 0.354553$.
- $q_1 = 1 - (1 - p_1)^5 = 0.887978 \implies p_2 = 0.40(0.5 q_1 + 0.5 q_1^2) = 0.335297$.

### Q7 *(LLR Check-Node BP Update vs Min-Sum)*
A degree-3 check node receives two extrinsic LLRs $L_1 = 2.0$ and $L_2 = -1.5$. Compute the outgoing LLR $L_{\mathrm{out}}$ via (i) exact probability-domain BP, (ii) the $\tanh/\operatorname{artanh}$ rule, and (iii) min-sum.

**Worked Answer:**
(i) $m_1(0) = (1 + e^{-2})^{-1} = 0.880797$, $m_2(0) = (1 + e^{1.5})^{-1} = 0.182426$; $m_{\mathrm{out}}(0) = m_1(0)m_2(0) + m_1(1)m_2(1) = 0.258134 \implies L_{\mathrm{out}} = \ln\frac{0.258134}{0.741866} = -1.055673$.
(ii) $2\operatorname{artanh}(\tanh(1.0)\tanh(-0.75)) = -1.055673$ (exact match).
(iii) Min-sum: $\operatorname{sgn}(2.0)\operatorname{sgn}(-1.5)\min(2.0, 1.5) = -1.5000$ (overestimates magnitude).

### Q8 *(2-Stage Cooley–Tukey FFT Complexity)*
Compare complex multiplication counts for a naive $N = 1024$ DFT vs a 2-stage $M = 32, L = 32$ Cooley–Tukey FFT.

**Worked Answer:**
Naive: $N^2 = 1{,}048{,}576$. 2-stage: $ML(1 + M + L) = 32 \cdot 32 \cdot 65 = 66{,}560$. Speedup: $15.75\times$.

### Q9 *(Tustin Frequency Pre-Warping)*
A digital filter sampled at $f_s = 1000\text{ Hz}$ requires a $-3\text{ dB}$ cutoff at $f_c = 200\text{ Hz}$. Compute the normalized digital cutoff $\Omega_c$ (rad/sample) and the pre-warped analog cutoff $\omega_c$ for $s = \frac{z-1}{z+1}$.

**Worked Answer:**
$\Omega_c = 2\pi(200/1000) = 0.4\pi \approx 1.256637\text{ rad/sample}$. Pre-warped analog cutoff: $\omega_c = \tan(0.2\pi) \approx 0.726543\text{ rad/s}$ (contrast with unwarped $1.256637\text{ rad/s}$, which would shift the digital cutoff noticeably higher).

### Q10 *(2D Sampling & Circular Lowpass)*
(a) How does diamond sampling compare in sample rate to rectangular sampling for a diamond-bandlimited signal?
(b) Evaluate the ideal circular lowpass filter ($\Omega_U = \pi/3$) at $(0, 0)$ and $(1, 0)$.

**Worked Answer:**
(a) Because odd-$p_1 + p_2$ spectral replicas cancel, diamond sampling requires **$2\times$ fewer samples** than rectangular sampling covering the same peak frequencies along $\omega_1$ and $\omega_2$.
(b) $h(0, 0) = \frac{(\pi/3)^2}{4\pi} = \frac{\pi}{36} \approx 0.08726646$; $h(1, 0) = \frac{(\pi/3) J_1(\pi/3)}{2\pi} = \frac{J_1(\pi/3)}{6} \approx 0.07583844$.

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository / Module | Files Read (Exact Counts) | Skipped / Excluded Assets (`[UNVERIFIED / SKIPPED]`) |
|---|---|---|
| `Part-IIA-Notes/3F7-Information Theory and Coding/` | 3 `.md` (`Information Theory Fundamentals and Source Coding.md` 484 L, `Channel Coding.md` 459 L, `Error-Correcting Codes.md` 444 L) | 31 PNGs (5 + 15 + 11); note `arithmetic-coding-encoding-algo.png` & `llr-message-passing.png` reconstructed cleanly from text equations in §04.1.5 and §04.3.4 |
| `Part-IIA-Notes/3F1-Signals and Systems/` | 5 `.md` (`Course Summary.md` stub 1 L, `Discrete-time Systems.md` 574 L, `Discrete Fourier Transform.md` 298 L, `Digital Filtering.md` 343 L, `Discrete and Continuous Random Processes.md` 162 L) | 1 PDF (`L16_handout.pdf`, 524 KB — `[UNVERIFIED / SKIPPED]`), 24 PNGs (11 + 2 + 2 + 9) |
| `Part-IIA-Notes/3F3-Statistical Signal Processing/` | 1 `.md` (`Statistical Signal Processing.md` 417 L) | 3 `.md` covered in Ch. 02–03 (`Probability.md`, `Random Processes.md`, `Estimation Theory and Inference.md`); 3 PNGs in `assets/Statstical Signal Processing/` [sic] |
| `IIB-Notes/4F5-notes/` | 1 `.tex` (`main.tex` 1,080 L — Ch. 2–4 drafted here; Ch. 1 non-redundant lemmas/proofs included, Stein/NP/Fisher/CRLB cross-ref'd to Ch. 03) | 1 PDF (`main.pdf`, 521 KB), 3 PNGs (`RSA.png`, `diffie-hellman.png`, `reed-solomon.png`) |
| `MLMI/4F8_Image_Processing_and_Image_Coding/` | 2 `.ipynb` (`1_Image_Processing_part1.ipynb` 488 L, `1_Image_Processing_part2.ipynb` 264 L) | 6 PNGs (`image1_01`–`1_06.png`); 2 byte-identical `.ipynb_checkpoints` |
| `MPHY0030/tutorials/image_filtering/` | 2 files (`script_fft.py` 27 L, `readme.md` 9 L) | `script_filtering.py` (deferred to Ch. 25 `L31`), `data/mri_prostate.dat` (206 KB binary CSV; synthetic non-square fallback authored in `L03`) |

**Total read:** 14 text/code files (including `Course Summary.md` stub and `readme.md`) across 4 read-only shallow clones at `/tmp/m04_sources`. **Skipped:** 2 PDFs, 67 PNGs, 1 `.dat` file, 2 checkpoint notebooks.

### B. Errata Resolution Register

| Erratum ID | Source & Location | Fix Applied in Chapter 04 |
|---|---|---|
| `E-P0-13` | `MLMI/4F8_Image_Processing_and_Image_Coding/1_Image_Processing_part1.ipynb` (1D DFT cell, L412–413) | Restored missing factor **`2`** in 1D DFT/IDFT exponent ($e^{\mp j\frac{2\pi nk}{N}}$, not $e^{\mp j\frac{\pi nk}{N}}$). |
| `E-P0-37` | `MPHY0030/tutorials/image_filtering/script_fft.py` L13, L15, L21–22 | Replaced `np.meshgrid(x, y)` (`'xy'`) with `indexing='ij'`, removed erroneous frequency-domain `kernel / kernel.sum()` normalization (set DC gain $H(0,0)=1$), added `np.fft.ifftshift` before `ifft2`, and extracted `.real` with `max(|imag|) < 1e-10` check (Lab `L03` M2). |
| `E-P1-04` | NumPy 2.x removals | Verified zero use of `np.int`, `np.float`, `np.bool`, `np.matrix`, `np.trapz` anywhere in Lab `L03`. |
| `E-P1-18` | `Part-IIA-Notes/3F1-Signals and Systems/Course Summary.md` (`L16_handout.pdf`) | Kept explicitly tagged `[UNVERIFIED / SKIPPED]`. |
| `E-P2-09` | `Part-IIA-Notes/3F3-.../assets/Statstical Signal Processing/` [sic] | Preserved literal upstream directory typo when logging skipped assets. |

### C. Additional Inline Mathematical Errata Fixed Directly From Source Files
- **`3F7/Information Theory Fundamentals and Source Coding.md`:** L23 (`P_{X_1,\ldots,X_n} = (...)` & `x_3` → `x_2`); L94–95 (summation indices); L257/270 (`A_{n,\epsilon}` → `A_{\epsilon,n}`); L267 (`X^n` → `x^n`); L306 (`|\mathcal{X}|^n` → `\mathcal{X}^n`).
- **`3F7/Error-Correcting Codes.md`:** L173 ("row in $H^\top$" → "row in $H$"); L413 (typo `\sqrt{2\pi\sigma}` / `\sqrt{2\pi}\sigma` → `\sqrt{2\pi\sigma^2}`).
- **`4F5-notes/main.tex`:** L115 (missing `P`); L119 (misplaced `x_1^n`); L334 (`iid` on non-identical `Bern(p_i)`); L578–581 (Ring multiplication is a monoid, not an Abelian group; Field non-zero multiplication typo); L617 (`p^{e-1}(p-1)` vs L626 missing `-1`); L688 (`a < p` → `p \nmid a`); L708 (primitive polynomial needs a generator of order $p^k - 1$); L768 (`(N-K) \times K` → `(N-K) \times N`); L798 (requires non-zero column of $\mathbf{G}$); L805 (triangle inequality RHS `d(a,b)` → `d(a,c)`); L814 (`\lfloor d_{\min}/2\rfloor` → `\lfloor(d_{\min}-1)/2\rfloor`, "errors" → "erasures"); L852 (`p^w(1-p^w)` → `p^w(1-p)^{N-w}`); L864 (`N-1` → `N-K`); L868 (`1 - P(E)` is prob. NOT in $\mathcal{C}$, not "in $\mathcal{C}^\perp$"); L897 (missing `\mathbf{X}` in IDFT); L919–925 (shift signs & `R_n` → `R_N`); L955 (`\mathcal{L}(\mathbf{x})` → `\mathcal{L}(\mathbf{X})`); L977 ("greater than $2t+1$" → "equals $2t+1$"); L1044 (`(1-p_1)(1-p_2)` → `(p_1-1)(p_2-1)`); L1060–1062 (missing second factor in exponent `1 + k(p_1-1)(p_2-1)`).
- **`3F1/Discrete-time Systems.md`:** L14 (`k < m` → `k > m`); L79 (missing `z^{-1}` terms in `\cos`); L141 (`e-j\theta` → `e^{-j\theta}`); L198 (corrupted term `b_1^{b-1}`); L292 (`A_{il}` omitted); L300 (`n_r` → `n_i`); L332–358 (duplicated Proof B inside Proof C, flagged in inventory); L483 (`\min(n-m,0)` → `\max(n-m,0)`).
- **`3F1/Discrete Fourier Transform.md`:** L116 (`1 - W_N` → `1 - W_N^m`); L183 (missing `n` in `W_N^{k'}`); L232 (`2\pi/L` → `2\pi/ML`); L244–246 (swapped labels `L` vs `M`, same total); L263 (`N-L` → `N-L-1` zeros for length `L+1` FIR).
- **`3F1/Digital Filtering.md`:** L99 ("cycles / sample" → "rad/sample"); L137 (`T_z` → `Tz`); L204 (`1/(s+p_i)` → `\omega_c^N/\prod(s-p_k)` for LHP poles); L214–215 (`\omega_\mu` → `\omega_u`, `\omega_|` → `\omega_l`); L261 (`12\pi` typo); L276 (`M/2` → `N/2`); L307/314 (missing absolute value `|\theta|`); L329 (real amplitude $A(\Omega)$ allows sign flips, not strictly $|G|$).
- **`3F1/Discrete and Continuous Random Processes.md`:** L49 (`X_0 X_k` → `X_n X_{n+k}`).
- **`3F3/Statistical Signal Processing.md`:** L230 (`y_{n+q}` → `v_{n+q}`); L264 (`P-1` → `P` to match L268).
- **`MLMI/4F8_Image_Processing_and_Image_Coding/1_Image_Processing_part1.ipynb` & `part2.ipynb`:** Part 1 L108 (`\Omega_2` → `\Omega_1`), L309/336 (`(u_2 - n\Delta_2)` → `(u_2 - m\Delta_2)`); Part 2 L132 (missing `1/\pi` in $J_0$ integral), L140 (missing `1/\beta^2` before $\int x J_0(x)\,\mathrm{d}x$), L195–197 (cosine window $\cos(\pi u/U)$ vs half-period $\cos(\pi u/(2U))$).

### D. Verification Environment Note
- **Offline VM:** Only Python 3.12 stdlib (plus `PIL`) is installed; `numpy`, `scipy`, and `matplotlib` are unavailable, with no `pip`/`apt` access. Every numerical value in Worked Examples `4.0`–`4.5`, Exercises `Q1`–`Q10`, and pure-Python algorithmic mirrors of Lab `L03` Milestones 1–3 passed in `scratch/verify_ch04_math.py`. Every Python fenced code block in Lab `L03` was syntax-checked via `ast.parse` and `py_compile`, and third-party runtime execution is tagged `[RUNTIME UNVERIFIED — offline VM]`.
