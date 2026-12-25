# Chapter 28 — Clinical Biostatistics, Literate R Workflows & Population-Scale Wearables Epidemiology

> **Module:** `M28` (Part VII — Medical Image Analysis & Healthcare Data Science) | **Difficulty:** Intermediate → Research | **Estimated Reading Time:** 4.0 h | **Lab Time:** 5.0 h | **Companion Lab:** `L38` (*Clinical RMarkdown & UKB Wearables Survival Pipeline — JupyterLab R Kernel*)

### Prerequisites
- **Chapter 03 (`M03`):** sampling distributions, point estimation, maximum likelihood, hypothesis testing, confidence intervals, and $p$-value interpretation.
- **Chapter 22 (`M22`):** confounding, mediation, collider/Berkson's bias, Simpson's paradox, and observational vs. causal effect estimation.
- Everything additional — **R & Tidyverse syntax**, `cut(..., right=FALSE)` interval boundaries, literate RMarkdown reporting, **de-identification** ($k$-anonymity, $\ell$-diversity, HIPAA Safe Harbor), **OR vs. RR** non-collapsibility and the Zhang–Yu conversion, **Welch's *t*-test** vs. Mann–Whitney $U$, Pearson $\chi^2$ vs. **Fisher's exact hypergeometric test**, Woolf & conditional MLE odds ratios, **NHS HES / ICD-9 / ICD-10** phenotyping, UK Biobank RAP **PySpark/`dxdata`** extraction, **Axivity AX3** QC & **ENMO/MVPA** bridge formulas, **time-to-event survival analysis** (right censoring, left truncation, **Cox PH** partial likelihood, Newton–Raphson estimation, scaled **Schoenfeld residuals**, and stratified Cox models) — is developed self-contained in **§28.0–§28.4**.

### Learning Objectives
By the end of this chapter, you will be able to:
1. Write reproducible, tidy R workflows inside **JupyterLab (R kernel)** and literate RMarkdown documents — preventing silent `cut()` boundary shifts, `NA` propagation in `aggregate()`/`pmin()`, phantom `NA` subset rows, and defunct `dplyr::funs()` crashes.
2. Quantify privacy guarantees ($k$-anonymity, distinct vs. entropy $\ell$-diversity, date shifting) and audit dataset provenance, SHA-256 checksums, and open-data licenses (`CC BY-SA 4.0`, `OGL v3.0`, Oxford Academic Use Licence).
3. Select, derive, and interpret clinical hypothesis tests and effect measures — Welch's *t*-test, Mann–Whitney $U$, Pearson $\chi^2$, Fisher's exact test, crude vs. conditional MLE $\mathrm{OR}$, and **$\mathrm{OR}$ vs. $\mathrm{RR}$** under high outcome prevalence.
4. Engineer a population-scale wearables pipeline from distributed PySpark/`dxdata` extraction (`left_semi` joins, `coalesce` date imputation) through Doherty et al. (2017) QC, ENMO/MVPA epoch summaries, and country-specific UK Biobank censoring rules.
5. Derive and diagnose multivariable **Cox proportional hazards** models on dual timescales (time-on-study and left-truncated age), evaluate proportionality via scaled **Schoenfeld residuals**, apply `strata(sex)`, and conduct BMI confounder-vs.-mediator sensitivity analyses.

---

## `28.0` R/Tidyverse & Clinical Epidemiology Bridge

### Unified Notation Bridge

`M28` synthesizes Cambridge `MSt-Healthcare-Data-Science` (literate RMarkdown, NHS HES artificial data, `CVD_Practical`, `COVID-MS`) and Oxford OxWearables `rap_wearables` (UK Biobank RAP PySpark + R accelerometry & survival pipeline). Per `02_NOTATION_AND_ANNOTATIONS.md` §1.1–§1.8, canonical symbols apply throughout Chapter 28:

| Concept | Canonical Symbol (Ch. 28) | Source Variants Replaced | Convention / Disambiguation |
|---|---|---|---|
| Scalars, column vectors, matrices | Italic $a, x, n, t$; bold lowercase $\mathbf{x}, \boldsymbol{\beta}$; bold uppercase $\mathbf{X}, \boldsymbol{\mathcal{I}}$ | Mixed plain/bold | Transpose $\top$; fixed uppercase $N, K$ for sample/group counts |
| Odds Ratio vs. Risk Ratio | $\mathrm{OR}, \mathrm{RR}$ | `C4M3 5.4` conflates `OR` with `"risk"` | Never write `(1 - OR)*100%` as risk reduction unless $p_0 \ll 1$ |
| Survival, hazard & cumulative hazard | $S(t), h(t\mid\mathbf{x}) = h_0(t)\exp(\boldsymbol{\beta}^\top\mathbf{x}), H(t)$ | Unspecified `h(t)` / `exp(coef)` | Hazard Ratio $\mathrm{HR}_j = \exp(\beta_j)$ per 1-unit increase in $x_j$ |
| Entry, exit & censoring indicator | Entry $L_i$ (left truncation), exit $T_i$, event $\delta_i \in \{0, 1\}$ | `age_entry_days`, `fu_time`, `ind_inc_cvd` | Disambiguate $\delta_i$ (censoring indicator) from Kronecker $\delta_{ij}$ and TD RPE $\delta_t$ |
| Information & log-likelihood units | Natural log $\ln$ (**nats**) | Unspecified `log` | Base-$e$ in logistic regression, entropy $\ell$-diversity, and Cox partial likelihood |
| Significance level & degrees of freedom | $\alpha$ (Type-I error, typically $0.05$), $\nu$ (df) | `alpha`, `df` | Disambiguate $\alpha$ from learning rate ($\eta$) and regularization ($\lambda$) |

---

### 1. R & Tidyverse Primer (For Python/NumPy Readers)

All R code in this chapter and Companion Lab `L38` is standardized on **JupyterLab (R kernel)** (`E-P2-05`). Unlike Python, R is **1-indexed**, copy-on-modify by default, and treats `NA` as a contagious three-valued logical missing sentinel:

| Idiom | Python / Pandas Equivalent | Critical R Gotcha |
|---|---|---|
| `x <- 5` | `x = 5` | Preferred assignment operator (reserve `=` for named arguments) |
| `df %>% filter(a > 0) %>% mutate(b = a * 2)` | `df.query("a > 0").assign(b=lambda d: d.a * 2)` | `%>%` (`magrittr`) or native `|>` (R ≥ 4.1) passes LHS as 1st arg |
| `factor(x, levels = c("Low", "High"))` | `pd.Categorical(x, ["Low", "High"])` | **First level = regression reference category** (`HR = 1` / `OR = 1`) |
| `cut(x, breaks = c(0, 55, 65, 120), right = FALSE, include.lowest = TRUE)` | `pd.cut(x, [0, 55, 65, 120], right=False, include_lowest=True)` | **Default `right = TRUE`** creates `(a, b]`: puts `55` into `"<55"` and drops `0`! |
| `data.table::fread(path, data.table = FALSE)` | `pd.read_csv(path)` | Fast C reader; `data.table = FALSE` returns standard `data.frame` |
| `dat[which(cond), ]` | `dat.loc[cond.fillna(False)]` | Bare `dat[cond, ]` emits **all-`NA` phantom rows** wherever `cond` is `NA`! |
| `min(x, na.rm = TRUE)` / `pmin(a, b, na.rm = TRUE)` | `np.nanmin(x)` / `np.fmin(a, b)` | Default `na.rm = FALSE` turns an entire patient's history into `NA` |
| `summarise(across(col, ~ mean(.x, na.rm = TRUE)))` | `df.groupby(...)[col].mean()` | Replaces defunct `dplyr::funs()` (removed in `dplyr >= 1.1.0`) |
| `ggplot(...) + coord_cartesian(ylim = c(0, 60))` | `ax.set_ylim(0, 60)` | `scale_y_continuous(limits = ...)` **deletes out-of-range rows before computing boxplots!** |
| `geom_point(aes(size = Wind))` | `sns.scatterplot(..., size="Wind")` | Static `size = col` outside `aes()` breaks legend mapping (`scale_size` no-op) |

---

### 2. Clinical Epidemiology Foundations

#### Odds Ratio ($\mathrm{OR}$) vs. Risk Ratio ($\mathrm{RR}$) — Non-Collapsibility Pitfall
For a binary exposure $E \in \{0, 1\}$ and outcome $Y \in \{0, 1\}$ with group risks $p_1 = P(Y = 1 \mid E = 1)$ and $p_0 = P(Y = 1 \mid E = 0)$:
$$\mathrm{RR} = \frac{p_1}{p_0}, \qquad \mathrm{OR} = \frac{p_1 / (1 - p_1)}{p_0 / (1 - p_0)}.$$
Algebraically solving for $\mathrm{RR}$ in terms of $\mathrm{OR}$ and baseline unexposed risk $p_0$ yields the exact **Zhang & Yu (1998) identity**:
$$\mathrm{RR} = \frac{\mathrm{OR}}{(1 - p_0) + p_0\,\mathrm{OR}}.$$
- **Rare-disease assumption ($p_0 \ll 1$):** $(1 - p_0) + p_0\,\mathrm{OR} \approx 1$, so $\mathrm{OR} \approx \mathrm{RR}$.
- **High-prevalence trap:** When $p_0 \approx 0.50$ (as in the Kaggle CVD dataset where $\sim 50\%$ have CVD!), $\mathrm{OR}$ **exaggerates** effects away from $1$: if $\mathrm{OR} < 1$, then $\mathrm{OR} < \mathrm{RR} < 1$; if $\mathrm{OR} > 1$, then $\mathrm{OR} > \mathrm{RR} > 1$. Reporting `(1 - OR) * 100%` as "percentage lower risk" **substantially overstates** the true risk reduction (`E-P0-44`).
- **Non-collapsibility:** Unlike $\mathrm{RR}$ and risk difference, the marginal $\mathrm{OR}$ is generally *not* a weighted average of stratum-specific $\mathrm{OR}$s — even in the complete absence of confounding!

#### Right Censoring vs. Left Truncation
- **Right censoring:** Participant $i$ is observed event-free up to exit time $T_i$ (study end, loss to follow-up, or death from another cause) without experiencing the outcome ($\delta_i = 0$). We know only that the true event time satisfies $T_i^* > T_i$.
- **Left truncation (delayed entry):** Participant $i$ only becomes observable if they remain event-free until entry time $L_i$ (e.g., age at accelerometer wear in an age-as-timescale analysis). Including $i$ in the risk set at time $t < L_i$ induces **immortal-time bias** because $i$ could not possibly have had an event prior to enrolment. The correct risk set is $\mathcal{R}(t) = \{j : L_j < t \le T_j\}$.

#### NHS HES, ICD-9 / ICD-10 Coding & UK Biobank Selection Bias
- **ICD-10 vs. ICD-9 phenotyping:** Both `MSt` and `rap_wearables` identify **ischaemic heart disease** via ICD-10 **`I20`–`I25`** (ICD-9 **`410`–`414`**); `rap_wearables` additionally includes **cerebrovascular disease** via ICD-10 **`I60`–`I69`** (ICD-9 **`430`–`438`**). Always **anchor** regular expressions (`^I2[0-5]|^I6`) so substring matches inside longer non-CVD codes cannot trigger false positives.
- **NHS HES `STARTAGE` infant encoding:** In Hospital Episode Statistics Admitted Patient Care (`hes_apc`), integer ages $\ge 7000$ denote **infants under 1 year** (specifically `7001`: $<1$ day, `7002`: $1$–$6$ days, …, `7007`: $9$–$11$ months). Treating `STARTAGE` as a plain numeric age in `[0, 120]` silently drops every infant episode!
- **NHS Artificial HES disclaimer:** NHS England's synthetic HES CSVs (`artificial_hes_apc`/`ae`) are generated by sampling *univariate marginal distributions* — they preserve single-column counts (e.g., `STARTAGE`) and schema, **not** true multi-column clinical correlations!
- **UK Biobank "healthy volunteer" selection bias:** Only $\sim 5.5\%$ of invited UK adults enrolled in UK Biobank (and fewer joined the 2013–2015 accelerometer sub-study, which also initially excluded the North West region). Participants are older, healthier, less deprived, and predominantly White compared to the general UK population. Absolute rates generalize poorly, though exposure–outcome hazard ratios are often more robust when confounding is controlled.

---

### Worked Example `28.0` — $\mathrm{OR}$ vs. $\mathrm{RR}$ and the Zhang–Yu Identity

1. **High-prevalence outcome (resembling `CVD dataset.xlsx`, $p_0 = 0.50$, $p_1 = 0.40$):**
   - True Risk Ratio: $\mathrm{RR} = 0.40 / 0.50 = \mathbf{0.800000}$ (**$20.00\%$** true relative risk reduction).
   - True Odds Ratio: $\mathrm{OR} = \frac{0.40 / 0.60}{0.50 / 0.50} = \frac{2}{3} = \mathbf{0.666667}$.
   - Naive `(1 - OR) * 100%` claim (`C4M3 5.4` error): **`33.33%`** — a **`66.67%` relative overstatement** of the true $20.0\%$ risk reduction!
   - Zhang–Yu check: $\frac{0.666667}{0.50 + 0.50(0.666667)} = \frac{0.666667}{0.833333} = \mathbf{0.800000}$ (exact).

2. **Rare-disease outcome ($p_0 = 0.01$, $p_1 = 0.008$):**
   - True $\mathrm{RR} = 0.008 / 0.01 = \mathbf{0.800000}$ ($20.00\%$ reduction).
   - True $\mathrm{OR} = \frac{0.008/0.992}{0.01/0.99} = \mathbf{0.798387}$ (naive `(1 - OR) = 20.16%`, only $0.81\%$ relative discrepancy).

---

## `28.1` Literate RMarkdown Reporting, Tidy Hygiene, Data Visualisation & De-Identification

### 1. Literate Programming & `MSt` Source Hygiene (`C4M3 5.2–5.9`, `Introduction to R`)

Literate reporting weaves narrative prose, LaTeX math (e.g., SNP heritability $h^2_g = 8.8\%$), inline computed values (`` `r round(mean_age, 1)` ``), figures, and interactive `DT::datatable` widgets into a single auditable HTML/PDF report so numbers can never drift from code.

#### Critical Remediation in `MSt-Healthcare-Data-Science`
1. **Corrupted UTF-8 source files (`E-P0-02`, `[CORRUPTED SOURCE]`):** **All 8** `C4M3 syntax/*.Rmd` files have **trailing binary ZIP archive bytes** (`PK\x07\x08...`) concatenated directly after the RMarkdown source — totalling `6,565 B` of readable UTF-8 text followed by **`28,349 B` of binary garbage** (`5.2`: 1,116 + 3,791; `5.3`: 671 + 7,181; `5.4`: 1,541 + 5,551; `5.5`: 472 + 1,982; `5.6`: 279 + 1,624; `5.7`: 827 + 700; `5.8`: 482 + 4,989; `5.9`: 1,177 + 2,531). **Fix:** strip bytes from the first `b"PK\x07\x08"` (or `b"PK\x03\x04"`) signature onward before opening or knitting (implemented in Lab `L38`).
2. **Copy-paste package installation bug (`E-P0-44`):** Four templates/scripts (`MSt HealthCare Data - Cambridge ICE.Rmd`, `R Intro.Rmd`, `README.Rmd`, etc.) run:
   ```r
   if(!require(DT)) install.packages("knitr", repos = "http://cran.us.r-project.org")  # BUG!
   ```
   It checks `DT`, installs **`knitr`**, uses insecure `http://`, and duplicates `ggplot2` checks. Replace with `requireNamespace("DT", quietly = TRUE)` and `install.packages("DT", repos = "https://cloud.r-project.org")`.
3. **NHS HES `cut()` boundary & infant-drop bug (`E-P0-44`, `C4M3 5.9:22–28`):** Default `cut(STARTAGE, breaks = c(0, 55, 65, 120))` uses `right = TRUE`, creating `(0, 55]`, `(55, 65]`, `(65, 120]` — misclassifying exact age `55` into `"< 55"`, age `65` into `"55-64"`, dropping age `0`, **and dropping every infant code `STARTAGE >= 7000` as `NA`**. Moreover, `!duplicated(PSEUDO_HESID)` deduplicates without sorting by `ADMIDATE`. **Fix:** sort by `ADMIDATE` first, extract `STARTAGE >= 7000` into `"Infant (<1 year)"`, and use `right = FALSE, include.lowest = TRUE`.
4. **Visualization & hygiene fixes (`E-P2-14`):** `C4M3 5.6:13` contains curly quotes (`#install.packages(“tidyverse”)`); `C4M3 5.5:17` loads unused `pracma`; `Introduction to R` section `"# Animated graphs"` renders a static facet without calling `gganimate`; `geom_point(size = airquality$Wind)` outside `aes()` disables `scale_size`; portfolio template defines `.infobox .caution` without matching CSS.

---

### 2. Formal De-Identification, Provenance Checksums & Data Licensing (`COVID-MS`)

The `COVID-MS` GDSI dataset (`1,141 × 47`) illustrates clinical open-data anonymization under HIPAA Safe Harbor rules:
- **Date shifting:** `stop_or_end_date_combined` is perturbed uniformly by $\Delta d \in \{-15, \dots, +15\}$ days per row (preserving approximate seasonality while preventing linkage to public hospital logs).
- **Top-coding & generalization:** ages are coarsened into 4 bins (`0`: $<18$, `1`: $18$–$50$, `2`: $51$–$70$, `3`: $\ge 71$) so no exact age $>90$ appears.

Let $Q$ be the **quasi-identifier (QI)** columns (e.g., `(age_band, sex)`), partitioning a dataset into **equivalence classes** $E_1, \dots, E_m$, and let $S$ be the sensitive clinical attribute (e.g., diagnosis).
- **$k$-anonymity:** Every equivalence class has size at least $k$:
  $$\min_{c \in \{1,\dots,m\}} |E_c| \ge k.$$
  *Weakness (homogeneity attack):* If all $k$ rows in $E_c$ share the exact same diagnosis, knowing someone is in $E_c$ discloses $S$ with $100\%$ certainty!
- **Distinct $\ell$-diversity:** Every equivalence class contains at least $\ell$ distinct sensitive values:
  $$\min_c \big|\{s_i : i \in E_c\}\big| \ge \ell.$$
- **Entropy $\ell$-diversity:** Stronger condition protecting against skewed classes (where 99 of 100 rows have one value): letting $p_{cs}$ be the fraction of class $E_c$ with sensitive value $s$,
  $$\min_c H(S \mid E_c) = \min_c \left(-\sum_s p_{cs} \ln p_{cs}\right) \ge \ln \ell \quad \Longleftrightarrow \quad \min_c \exp\!\big(H(S \mid E_c)\big) \ge \ell \quad (\text{nats}).$$

#### Checksum & License Governance Flags
- **`E-P0-04` — Failed `COVID-MS/SHA256SUMS.txt`:** **All 3** SHA-256 digests mismatch the files on disk (verified directly in §Worked Example `28.1`). Treat provenance as modified/unverified and never cite `SHA256SUMS.txt` as valid.
- **License contradictions (`E-P2-01`..`04`):** `CDV dataset/LICENSE.txt` and `Heart Attack/LICENSE.txt` state `CC0` on line 1 while containing full **`CC BY-SA 4.0`** legal text; `COVID-MS/README.txt` states `CC BY 4.0` vs. `LICENSE.txt` **`CC BY-SA 4.0`**; `HES artificial data/README.md` mislabels NHS England's **`OGL v3.0`** as `"creative common licence"`; `rap_wearables` is governed by the Oxford **Academic Use Licence** (non-commercial, attribution required).

---

### Worked Example `28.1` — Real `artificial_hes_apc_0102.csv` Audit, Checksums & Privacy

1. **Direct audit of `artificial_hes_apc_0102.csv` (`10,000` rows, `193` cols, `43` `DIAG_*` cols):**
   - Full-file `STARTAGE` boundary counts: `age == 0`: **`0`**, `age == 55`: **`116`**, `age == 65`: **`133`**, infants (`STARTAGE >= 7000`, range `7001–7007`): **`839`**.
   - CHD (`I20`–`I25`) subset: **`874` episode rows** (`11` at age `55`, `11` at age `65`, **`69` infant rows**).
   - Unique-patient (`PSEUDO_HESID`) counts comparing buggy `C4M3 5.9` vs. fixed `ADMIDATE`-sorted `right = FALSE` + `"Infant (<1 year)"`:

   | Age Group | Buggy `C4M3 5.9` (`right=TRUE`, unsorted) | Fixed (`right=FALSE`, `ADMIDATE` sorted) |
   |---|---:|---:|
   | `Infant (<1 year)` (`>= 7000`) | *Silently dropped!* (`0`) | **`58`** |
   | `Young` (`0–54` fixed / `1–55` buggy) | `388` | **`380`** |
   | `Middle aged` (`55–64` fixed / `56–65` buggy) | `85` | **`84`** |
   | `Old` (`65–119` fixed / `66–120` buggy) | `212` | **`218`** |
   | `Unknown / Other` | *Silently dropped!* (`0`) | **`3`** |
   | **Total unique CHD patients** | **`685`** | **`743`** (`+58` infants + `3` unknown!) |

2. **`COVID-MS/SHA256SUMS.txt` Verification (`E-P0-04`):**
   - `GDSI_OpenDataset_Final.csv`: expected `8aafa48e4f...` $\ne$ actual `57e584ca4d...` (**FAIL**).
   - `LICENSE.txt`: expected `e96e89b886...` $\ne$ actual `aa2e13f86b...` (**FAIL**).
   - `README.txt`: expected `ef20e0a263...` $\ne$ actual `27911d3e31...` (**FAIL**).

3. **Distinct vs. Entropy $\ell$-Diversity on a 6-Row Microdata Table:**
   - Class `("50-59", "F")` ($n=3$): `["CVD", "Diabetes", "CVD"]` $\implies$ distinct $\ell = 2$, $H = -\big(\frac{2}{3}\ln\frac{2}{3} + \frac{1}{3}\ln\frac{1}{3}\big) = 0.636514\text{ nats}$, effective diversity $\exp(H) = \mathbf{1.889882 < 2.0}$ (**passes distinct $2$-diversity, fails entropy $2$-diversity!**).
   - Class `("60-69", "M")` ($n=3$): `["Asthma", "CVD", "Diabetes"]` $\implies$ distinct $\ell = 3$, $H = \ln 3 = 1.098612\text{ nats}$, $\exp(H) = \mathbf{3.000000}$.
   - Overall table satisfies **$k = 3$-anonymity** and **distinct $\ell = 2$-diversity**, *not* entropy $2$-diversity.

---

## `28.2` Clinical EDA & Hypothesis Testing (`CVD_Practical`)

`M2 practical/CVD_Practical.Rmd` analyzes the observational Kaggle CVD cohort (`70,000 × 13`, sheet `cardio_train`, `age` supplied in days $\to$ `age / 365.25` years).

### 1. Pragmatic Plausibility Cleaning
Extreme coding artifacts (e.g., negative blood pressures, systolic BP $> 10{,}000\text{ mmHg}$, weight $= 10\text{ kg}$) skew the **sample mean** far more than the **median** (50% breakdown point). `CVD_Practical.Rmd` replaces implausible values with `NA` **rather than deleting entire patient records**, and invalidates *both* paired BP readings if either fails:
- `weight` $\in [30, 300]\text{ kg}$;
- `ap_hi` $\in [70, 250]\text{ mmHg}$, `ap_lo` $\in [40, 150]\text{ mmHg}$, **and** `ap_hi > ap_lo`.

*(Fixes: add chunk option `results='asis'` when printing `knitr::kable()` inside a `for` loop — L150–156; note `inner_join` at L203 silently drops `height` because `height` was excluded from `after`; remove empty `## d)` heading.)*

---

### 2. Core Two-Group & Contingency Hypothesis Tests

#### Welch's Two-Sample *t*-Test (Unequal Variances) vs. Mann–Whitney $U$
Given independent groups of sizes $n_1, n_2$ with sample means $\bar{x}_1, \bar{x}_2$ and sample variances $s_1^2, s_2^2$, define $v_k = s_k^2 / n_k$:
$$t_W = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{v_1 + v_2}}, \qquad \nu \approx \frac{(v_1 + v_2)^2}{\dfrac{v_1^2}{n_1 - 1} + \dfrac{v_2^2}{n_2 - 1}} \quad (\text{Welch–Satterthwaite df}).$$
Inspect histograms and QQ plots (checking tails and skew); remember with $N \approx 70{,}000$, formal normality tests reject tiny irrelevant deviations and negligible mean differences yield $p \ll 0.001$ — always report **effect sizes and 95% CIs** alongside $p$-values! If distributions are heavily skewed, use the **Mann–Whitney $U$ (Wilcoxon rank-sum)** test as sensitivity analysis — noting it tests **stochastic dominance** $P(X_1 > X_2) \ne \frac{1}{2}$, *not* strictly equal medians unless the two groups share identical distribution shape.

#### Pearson's $\chi^2$ Test vs. Fisher's Exact Hypergeometric Test ($2\times 2$ Tables)
For observed cell counts $\begin{pmatrix} a & b \\ c & d \end{pmatrix}$ with row totals $r_1 = a+b, r_2 = c+d$, column totals $c_1 = a+c, c_2 = b+d$, and grand total $N = r_1 + r_2$:
- **Expected counts under independence:** $E_{ij} = \frac{r_i c_j}{N}$.
- **Pearson's $\chi^2$ ($\nu = 1$, valid when all $E_{ij} \ge 5$):**
  $$\chi^2 = \sum_{i,j} \frac{(O_{ij} - E_{ij})^2}{E_{ij}} = \frac{N(ad - bc)^2}{r_1 r_2 c_1 c_2}.$$
  Yates' continuity correction replaces $|ad - bc|$ by $\max(0, |ad - bc| - N/2)$.
- **Fisher's exact test (mandatory when any $E_{ij} < 5$):** Conditioning on fixed margins $(r_1, r_2, c_1, c_2)$, cell $A$ follows the central **hypergeometric distribution**:
  $$P(A = k \mid r_1, r_2, c_1, c_2) = \frac{\binom{r_1}{k}\binom{r_2}{c_1 - k}}{\binom{N}{c_1}}.$$
  The two-sided exact $p$-value sums $P(A = k)$ over all feasible $k \in [\max(0, c_1 - r_2),\, \min(r_1, c_1)]$ satisfying $P(A = k) \le P(A = a)$.

#### Sample Odds Ratio (Woolf CI) vs. Conditional MLE Odds Ratio
- **Unconditional sample (cross-product) OR & Woolf Wald 95% CI:**
  $$\widehat{\mathrm{OR}} = \frac{ad}{bc}, \qquad \mathrm{SE}(\ln\widehat{\mathrm{OR}}) = \sqrt{\frac{1}{a} + \frac{1}{b} + \frac{1}{c} + \frac{1}{d}}, \qquad \exp\!\Big(\ln\widehat{\mathrm{OR}} \pm z_{0.975}\,\mathrm{SE}\Big).$$
  If any cell is $0$, the **Haldane–Anscombe correction** adds $+0.5$ to all four cells.
- **Conditional MLE $\widehat{\mathrm{OR}}_{\text{CMLE}}$ (`fisher.test()`):** Under the **Fisher noncentral hypergeometric distribution** with odds-ratio parameter $\psi$,
  $$P_\psi(A = k) = \frac{\binom{r_1}{k}\binom{r_2}{c_1 - k}\,\psi^k}{\sum_{j} \binom{r_1}{j}\binom{r_2}{c_1 - j}\,\psi^j}.$$
  $\widehat{\mathrm{OR}}_{\text{CMLE}}$ uniquely solves $\mathbb{E}_\psi[A] = a$ (shrinking slightly toward $1$ relative to $ad/(bc)$ for finite samples).

#### Multivariable Logistic Regression (`C4M3 5.4`, `E-P0-44`)
Fitting `glm(cardio ~ age + gender + smoke + alco + active, family = binomial)` models log-odds:
$$\operatorname{logit}\!\big(P(Y=1 \mid \mathbf{x})\big) = \ln\frac{P(Y=1\mid\mathbf{x})}{1 - P(Y=1\mid\mathbf{x})} = \beta_0 + \boldsymbol{\beta}^\top \mathbf{x}.$$
Thus $\exp(\beta_{\text{active}})$ is an **adjusted $\mathrm{OR}$** — *never* an adjusted $\mathrm{RR}$ when outcome prevalence is $\sim 50\%$ (`E-P0-44`)! To estimate true adjusted $\mathrm{RR}$ directly in a cross-sectional study, use either **modified Poisson regression** with sandwich/robust SEs (`glm(..., family = poisson)` + `sandwich::vcovHC(..., type = "HC0")`) or **marginal standardization** (average predicted risks under `active=1` vs. `active=0`). Prefer profile-likelihood `confint()` over Wald `confint.default()` in small samples.

---

### Worked Example `28.2` — Welch's *t*, $\chi^2$, Fisher Exact, Woolf CI & CMLE $\mathrm{OR}$

1. **Systolic BP Comparison (CVD vs. No CVD):**
   - CVD: $n_1 = 120, \bar{x}_1 = 136.0, s_1 = 18.0\text{ mmHg}$ ($v_1 = 2.70$).
   - No CVD: $n_2 = 150, \bar{x}_2 = 121.0, s_2 = 12.0\text{ mmHg}$ ($v_2 = 0.96$).
   - Difference $= \mathbf{15.00\text{ mmHg}}$, $\mathrm{SE} = \sqrt{2.70 + 0.96} = \mathbf{1.913113\text{ mmHg}}$, $t_W = \mathbf{7.840626}$, Welch–Satterthwaite $\nu = \mathbf{198.61}$, asymptotic 95% CI ($z=1.96$): **`[11.2504, 18.7496]` mmHg**.

2. **$2 \times 2$ Contingency Table ($a = 18, b = 12, c = 8, d = 22$, $N = 60$):**
   - Expected counts under independence: $E = \begin{pmatrix} 13.0 & 17.0 \\ 13.0 & 17.0 \end{pmatrix}$ (all $\ge 5$).
   - Pearson $\chi^2 = \mathbf{6.787330}$ ($p = \mathbf{0.009181}$); Yates-corrected $\chi^2 = \mathbf{5.497738}$ ($p = \mathbf{0.019041}$).
   - Two-sided **Fisher's exact test**: $P_{\text{obs}} = 0.007244$, $p = \mathbf{0.018244}$.
   - Sample $\widehat{\mathrm{OR}} = (18 \times 22)/(12 \times 8) = \mathbf{4.125000}$, $\mathrm{SE}(\ln\widehat{\mathrm{OR}}) = \mathbf{0.556187}$, Woolf 95% CI = **`[1.3867, 12.2702]`**.
   - Exact **conditional MLE $\widehat{\mathrm{OR}}_{\text{CMLE}}$** solving $\mathbb{E}_\psi[A] = 18.000000000$: **`4.021119`** (notice the slight downward shrinkage vs. $4.125$).

---

## `28.3` Cloud Extraction & Accelerometry QC (`rap_wearables` NB1–NB3)

### 1. UK Biobank RAP PySpark/`dxdata` Extraction (`1_Extract_Data.ipynb`)

On the DNAnexus Research Analysis Platform (RAP), UK Biobank holds participant fields in wide Spark tables (`participant`), linked inpatient hospital episodes in `hesin` + `hesin_diag`, and mortality in `death` + `death_cause`:
1. **Field resolution:** `candidate_field_list.txt` IDs expand via regex `^p{id}(_i\d+)?(_a\d+)?$` (baseline instance `i0`, plus `p6150_i{1,2}` and `p53_i{1,2}` for repeat prevalent-CVD checks). Replace removed-in-Python-3.12 **`distutils.version.LooseVersion`** (`E-P1-06`) with a tuple key `tuple(int(x) for x in re.findall(r"\d+", f.name))`, check `f"_{instance}"` boundary, and add a `None` guard on `find_field`.
2. **Episode-date imputation:** `dateepiimp` in NB1 C38 falls back only from `epistart` to `disdate`. Align with UK Biobank's documented priority order (`coalesce(epistart, admidate, epiend, disdate)`).
3. **Distributed `left_semi` join (`E-P0-45`):** NB1 C42 runs `participant_wacc_data.select("eid").rdd.flatMap(...).collect()` and passes $\sim 100{,}000$ IDs into `.isin()` — crashing/stalling the Spark driver! Replace with a distributed **`left_semi` join**:
   ```python
   wacc_eids = participant_wacc_data.select("eid").distinct()
   hes_wacc_data = hes_data.join(wacc_eids, on="eid", how="left_semi")
   ```
4. **Anchored DNAnexus paths (`E-P0-45`):** Anchor destinations with leading `/` (`/users/<user_name>/...`). Never run `dx upload -r ../rap_wearables` (NB1 C56 fails under `cdt_instructions.md:35–36` and uploads giant raw CSVs ignoring `.gitignore`!).

---

### 2. Axivity AX3 Protocol, Doherty QC & UKB Censoring (`2_Further_Prep_in_R.Rmd` & `3_Explore_Accelerometer_Data.Rmd`)

- **Device protocol:** Dominant-wrist **Axivity AX3**, **100 Hz** triaxial sampling, $\pm 8\,g$ dynamic range, 7 consecutive days (`120,960` 5-second epochs). Note temperature and light are recorded (temperature supports calibration) — no heart rate or GPS.
- **Doherty et al. (2017) QC exclusions:**
  1. Good auto-calibration (`quality_good_calibration == "Yes"`).
  2. $< 1\%$ clipped readings both **before** and **after** calibration (`clips < 0.01 * total_reads`).
  3. Good wear time (`quality_good_wear_time == "Yes"`, i.e., $\ge 3$ days total **and** wear in every hour of the 24-hour day to prevent diurnal missingness bias).
  4. Plausible overall acceleration (`overall_activity < 100` m$g$).
- **Country-specific record censoring dates (December 2022 UKB release rule):** *"last day of the month whose record count exceeds 90% of the mean of the preceding 3 months"*: **England `2021-09-30`**, **Wales `2018-02-28`**, **Scotland `2021-07-31`**. Earlier individual censoring occurs at loss-to-follow-up (Field `191`) or death.
- **Dual baseline reminder:** Baseline for incident CVD is **`date_end_accel` (2013–2015)**, *not* initial UKB recruitment (2006–2010)!

> **Prerequisite Bridge Box — Raw Triaxial ENMO & MVPA Definitions (`E-P1-12` — Absent Upstream)**
> `rap_wearables` operates solely on *precomputed* UKB Showcase tabular summaries (5-s epoch fractions `1`–`300` m$g$) and never computes raw waveforms. For readers working directly with raw 100 Hz `.cwa`/`.bin` data (e.g., `biobankAccelerometerAnalysis` or `GGIR`), let $\mathbf{a}_t = (a_{x,t}, a_{y,t}, a_{z,t})^\top$ denote calibrated triaxial acceleration in gravitational units ($g = 9.81\text{ m s}^{-2}$). The **Euclidean Norm Minus One ($\mathrm{ENMO}$)** subtracts Earth's gravity and truncates negative sensor-noise values at zero:
> $$\mathrm{ENMO}_t = \max\!\left(0,\; \sqrt{a_{x,t}^2 + a_{y,t}^2 + a_{z,t}^2} - 1\right) \times 1000 \quad [\text{m}g].$$
> Common wrist-worn ENMO intensity cut-points (illustrative; device/population-dependent): sedentary/sleep $< 30$–$40\text{ m}g$, light activity $\sim 40$–$99\text{ m}g$, **moderate-to-vigorous physical activity ($\mathrm{MVPA}$) $\ge 100\text{ m}g$**, vigorous $\ge 400\text{ m}g$.

#### Complete Bug Resolution (`E-P0-45`, `E-P1-06` in `NB2` & `NB3`)
1. **`NB2:150` & `NB2:480` missing `na.rm = TRUE` (SEVERE LOGIC BUG):** `aggregate(dat_hes_rel$date_hes, list(dat_hes_rel$eid), min)` returns **`NA` for a participant's first CVD date** whenever *any* single episode row has an `NA` date — silently misclassifying true CVD cases as disease-free! `pmin(date_cens, date_death)` at L480 suffers the same bug. **Fix:** pass `na.rm = TRUE` to both (guarding empty all-`NA` vectors to return `as.Date(NA)` rather than `Inf`).
2. **`NB2:143, 507` unanchored regex:** `"I2[0-5]|I6"` lacks start anchors; fix to **`"^I2[0-5]|^I6"`**.
3. **`NB2:216, 224, 232, 241, 470` phantom `NA` rows:** `dat[cond, ]` emits all-`NA` rows when `cond` is `NA`. Wrap with `which(cond)` (or `dplyr::filter`).
4. **`NB2:291–293` locale dates, `NB2:366–378` alcohol, `NB2:506–510` death cause:** `%B` breaks on non-English OS locales (use `Sys.setlocale("LC_TIME", "C")` or numeric `month_birth`); recode `"Do not know"` in `alcohol` to `NA`; filter `level == 1` if targeting primary underlying cause of death.
5. **`NB3:302` defunct `dplyr::funs()` crash:** Removed in `dplyr >= 1.1.0`. Replace `summarise_at(vars(value), funs(mean(., na.rm = TRUE)))` with `summarise(across(value, ~ mean(.x, na.rm = TRUE)), .groups = "drop")`.
6. **`NB3:178–180` `cut()` drops exact age `45.0`:** Default `right = TRUE` with `breaks = c(45, 55, 65, 75, 80)` drops `age == 45.0` as `NA` (contradicting `NB2:308`!). Use `right = FALSE, include.lowest = TRUE`.
7. **`NB3:188, 201, 213, 231, 250, 274` boxplot truncation:** `scale_y_continuous(limits = ...)` **deletes outliers before computing quartiles/whiskers**. Use **`coord_cartesian(ylim = ...)`** to zoom visually while preserving true statistics! Also fix copy-pasted `"Acceleration by Time of Day"` titles and `"Cummulative"` typo (`NB3:356–388`).

---

### Worked Example `28.3` — ENMO, Week-Hours Conversion & Boxplot Truncation

1. **ENMO calculations ($\mathbf{a}_t$ in $g$):**
   - Static upright $(0.0, 0.0, 1.0)$: $\|\mathbf{a}\|_2 = 1.000000\,g \implies \mathrm{ENMO} = \mathbf{0.00\text{ m}g}$ (not MVPA).
   - Tilted static $(0.6, 0.0, 0.8)$: $\|\mathbf{a}\|_2 = \sqrt{0.36 + 0.64} = 1.000000\,g \implies \mathrm{ENMO} = \mathbf{0.00\text{ m}g}$ (orientation-invariant!).
   - Brisk walking $(0.75, 0.45, 0.82)$: $\|\mathbf{a}\|_2 = 1.198916\,g \implies \mathrm{ENMO} = \mathbf{198.92\text{ m}g}$ ($\ge 100\text{ m}g$: **MVPA**).
2. **Fraction-of-week conversion (`NB3:158`):** `0.045` of the week above $100\text{ m}g$ equals $0.045 \times 24 \times 7 = \mathbf{7.56\text{ h/week}}$ ($= \mathbf{64.80\text{ min/day}}$).
3. **Quantifying the `scale_y_continuous(limits = c(0, 60))` distortion** on $x = [12, 18, 22, 25, 28, 31, 35, 42, 75, 90]$ m$g$:

   | Method | $n$ retained | $Q_1$ | Median | $Q_3$ | $\mathrm{IQR}$ | Whiskers |
   |---|---:|---:|---:|---:|---:|---|
   | True / `coord_cartesian(ylim=c(0,60))` | `10` | `22.75` | **`29.50`** | `40.25` | **`17.50`** | `[12, 42]` |
   | Buggy `scale_y_continuous(limits=c(0,60))` | `8` | `21.00` | **`26.50`** | `32.00` | **`11.00`** | `[12, 42]` |

   Silently dropping `[75, 90]` shifts the displayed median down by **`-3.0` m$g$** and shrinks the IQR by **`37.1%`**!

---

## `28.4` Time-to-Event Survival Analysis: Cox PH, Schoenfeld Residuals & Sensitivity (`rap_wearables` NB4)

### 1. Survival Calculus & Cox Proportional Hazards Model

Let $T^* > 0$ be the event time, $f(t)$ its density, $S(t) = P(T^* > t) = \int_t^\infty f(u)\,du$ the **survival function**, $h(t) = \lim_{\Delta t \to 0^+} \frac{P(t \le T^* < t+\Delta t \mid T^* \ge t)}{\Delta t} = \frac{f(t)}{S(t)}$ the **instantaneous hazard**, and $H(t) = \int_0^t h(u)\,du$ the **cumulative hazard**. They satisfy:
$$S(t) = \exp\!\big(-H(t)\big), \qquad h(t) = -\frac{\mathrm{d}}{\mathrm{d}t}\ln S(t).$$

The **Cox proportional hazards (PH)** semi-parametric model specifies:
$$h(t \mid \mathbf{x}_i) = h_0(t)\exp\!\big(\boldsymbol{\beta}^\top \mathbf{x}_i\big),$$
where $h_0(t) \ge 0$ is an unspecified baseline hazard. Notice $h_0(t)$ **cancels identically** in the **hazard ratio** comparing covariate profiles $\mathbf{x}_a$ and $\mathbf{x}_b$:
$$\mathrm{HR}(\mathbf{x}_a, \mathbf{x}_b) = \frac{h(t \mid \mathbf{x}_a)}{h(t \mid \mathbf{x}_b)} = \exp\!\big(\boldsymbol{\beta}^\top(\mathbf{x}_a - \mathbf{x}_b)\big) \quad (\text{constant in time } t!).$$

#### Partial Likelihood, Score, Fisher Information & Newton–Raphson
Suppose distinct event times occur at $t_1 < t_2 < \dots < t_d$ (for ties, R's `coxph()` defaults to the **Efron** approximation, superior to Breslow). With entry time $L_i$ and exit time $T_i$, the risk set at time $t$ is $\mathcal{R}(t) = \{j : L_j < t \le T_j\}$. Conditioning on an event occurring at $t_i$, the probability it strikes individual $i$ cancels $h_0(t_i)$:
$$L_p(\boldsymbol{\beta}) = \prod_{i:\,\delta_i=1} \frac{\exp(\boldsymbol{\beta}^\top \mathbf{x}_i)}{\sum_{j \in \mathcal{R}(t_i)} \exp(\boldsymbol{\beta}^\top \mathbf{x}_j)}, \qquad \ell_p(\boldsymbol{\beta}) = \sum_{i:\,\delta_i=1} \left[\boldsymbol{\beta}^\top \mathbf{x}_i - \ln\!\sum_{j \in \mathcal{R}(t_i)} \exp(\boldsymbol{\beta}^\top \mathbf{x}_j)\right].$$
Define the risk-set weighted moments at $t_i$:
$$S^{(0)}_i = \sum_{j\in\mathcal{R}(t_i)} e^{\boldsymbol{\beta}^\top\mathbf{x}_j}, \qquad \bar{\mathbf{x}}_i(\boldsymbol{\beta}) = \frac{1}{S^{(0)}_i}\sum_{j\in\mathcal{R}(t_i)} \mathbf{x}_j\, e^{\boldsymbol{\beta}^\top\mathbf{x}_j}, \qquad \mathbf{V}_i(\boldsymbol{\beta}) = \frac{1}{S^{(0)}_i}\sum_{j\in\mathcal{R}(t_i)} (\mathbf{x}_j - \bar{\mathbf{x}}_i)(\mathbf{x}_j - \bar{\mathbf{x}}_i)^\top e^{\boldsymbol{\beta}^\top\mathbf{x}_j}.$$
Differentiating $\ell_p(\boldsymbol{\beta})$ gives the **score vector** and **observed Fisher information matrix** (positive semidefinite $\implies$ $\ell_p$ is globally concave!):
$$\mathbf{U}(\boldsymbol{\beta}) = \nabla \ell_p(\boldsymbol{\beta}) = \sum_{i:\,\delta_i=1} \big(\mathbf{x}_i - \bar{\mathbf{x}}_i(\boldsymbol{\beta})\big), \qquad \boldsymbol{\mathcal{I}}(\boldsymbol{\beta}) = -\nabla^2 \ell_p(\boldsymbol{\beta}) = \sum_{i:\,\delta_i=1} \mathbf{V}_i(\boldsymbol{\beta}) \succeq \mathbf{0}.$$
Newton–Raphson iterates $\boldsymbol{\beta}^{(k+1)} = \boldsymbol{\beta}^{(k)} + \boldsymbol{\mathcal{I}}(\boldsymbol{\beta}^{(k)})^{-1}\mathbf{U}(\boldsymbol{\beta}^{(k)})$ to $\hat{\boldsymbol{\beta}}$, with covariance $\widehat{\mathrm{Cov}}(\hat{\boldsymbol{\beta}}) = \boldsymbol{\mathcal{I}}(\hat{\boldsymbol{\beta}})^{-1}$. Evaluating at $\boldsymbol{\beta}=\mathbf{0}$ recovers the **score (log-rank) test** $\chi^2_{\text{score}} = \mathbf{U}(\mathbf{0})^\top \boldsymbol{\mathcal{I}}(\mathbf{0})^{-1} \mathbf{U}(\mathbf{0})$.

---

### 2. Scaled Schoenfeld Residuals, Stratification & BMI Sensitivity (`NB4`)

- **Schoenfeld residuals (`cox.zph()`):** At each event time $t_i$,
  $$\mathbf{r}_i = \mathbf{x}_i - \bar{\mathbf{x}}_i(\hat{\boldsymbol{\beta}}).$$
  Because $\mathbf{U}(\hat{\boldsymbol{\beta}}) = \mathbf{0}$, they satisfy the exact zero-sum identity $\sum_{i:\,\delta_i=1} \mathbf{r}_i = \mathbf{0}$.
- **Scaled Schoenfeld residuals (Grambsch & Therneau, 1994):** With $d$ total events,
  $$\mathbf{r}_i^* = d\,\widehat{\mathrm{Cov}}(\hat{\boldsymbol{\beta}})\,\mathbf{r}_i + \hat{\boldsymbol{\beta}}.$$
  If the true effect is time-varying $\boldsymbol{\beta}(t)$, then $\mathbb{E}[\mathbf{r}_i^*] \approx \boldsymbol{\beta}(t_i)$. A horizontal smoothing spline with $\pm 2\hat{\sigma}$ band supports proportional hazards; a nonzero slope signals non-PH!
- **Stratified Cox PH (`strata(sex)`):** When a categorical covariate such as `sex` violates PH, stratification assigns each stratum $s$ its **own unrestricted baseline hazard $h_{0s}(t)$** while pooling a common $\boldsymbol{\beta}$ across strata:
  $$h_s(t \mid \mathbf{x}_i) = h_{0s}(t)\exp(\boldsymbol{\beta}^\top\mathbf{x}_i), \qquad L_p^{\text{strat}}(\boldsymbol{\beta}) = \prod_{s} L_{p,s}(\boldsymbol{\beta}).$$
  *(Trade-off: you no longer estimate a separate $\mathrm{HR}$ for the stratifying variable `sex`.)*
- **Dual timescales:**
  - *Time-on-study:* `Surv(fu_time, ind_inc_cvd) ~ ... + age_entry_years`
  - *Left-truncated age-as-timescale:* `Surv(age_entry_days, age_exit_days, ind_inc_cvd) ~ ...` (often preferred in epidemiology because baseline hazard $h_0(\text{age})$ directly captures age non-linearly!).
- **BMI sensitivity — confounder vs. mediator (cf. Ch. 22):** If high BMI *reduces* physical activity and *increases* CVD, BMI is a **confounder** (adjust for it). If physical activity *reduces* BMI which in turn *reduces* CVD, BMI is a **mediator** (adjusting for it blocks the indirect pathway and attenuates the total effect!). `rap_wearables` NB4 therefore runs the primary model *without* BMI and a sensitivity model *with* BMI, inspecting the shift in the Q4-vs.-Q1 $\mathrm{HR}$ (noting upstream prose L263 hardcodes `"0.64 to 0.72"` — always compute programmatically from `summary(fit)$conf.int`!).
- **Modernization fixes (`NB4`, `E-P1-06`):** Replace deprecated `ggplot2` `size =` inside `geom_vline`, `geom_segment`, and `geom_errorbar` with **`linewidth =`**; remove bogus `units(dat$overall_activity_quarters) <- "mg"` (categorical factor!); fix garbled `"±2σ±2 band"` (L108) and stray H1 comment `#` (L19); drop unused `IRdisplay`/`dplyr` imports; standardize execution on **JupyterLab (R kernel)** (`E-P2-05`).

---

### Worked Example `28.4` — Exact Cox PH Partial Likelihood, Left Truncation & Schoenfeld Residuals

Consider 6 participants with binary exposure $x_i = 1$ (Active) vs. $0$ (Inactive), left-truncation entry $L_i$, exit $T_i$, event $\delta_i$, and stratum `sex`:

| ID | Entry $L_i$ | Exit $T_i$ | Event $\delta_i$ | Active $x_i$ | Sex |
|---:|---:|---:|---:|---:|:---:|
| 1 | `0` | `2` | `1` | `0` | `M` |
| 2 | `0` | `4` | `1` | `0` | `F` |
| 3 | `1` | `5` | `0` | `1` | `M` |
| 4 | **`3`** | `6` | `1` | `1` | `F` |
| 5 | `0` | `8` | `1` | `0` | `M` |
| 6 | `0` | `10` | `0` | `1` | `F` |

*(Notice participant 4 enters at $L_4 = 3$, so they are **excluded** from $\mathcal{R}(2) = \{1, 2, 3, 5, 6\}$!)*

1. **Unstratified log-rank score test ($\beta = 0$):**
   $\ell_p(0) = -5.010635$, $U(0) = -1.166667$, $\mathcal{I}(0) = 0.952222$, $\chi^2_{\text{score}} = U(0)^2/\mathcal{I}(0) = \mathbf{1.429405}$.

2. **Newton–Raphson MLE (5 iterations to $|U(\hat{\beta})| = 0.000 \times 10^0$):**
   - $\hat{\beta} = \mathbf{-1.314887}$, $\mathrm{SE}(\hat{\beta}) = \mathbf{1.172310}$, $\ell_p(\hat{\beta}) = -4.277433$, $\mathrm{LRT} = 2(\ell_p(\hat{\beta}) - \ell_p(0)) = \mathbf{1.466405}$.
   - $\widehat{\mathrm{HR}} = e^{-1.314887} = \mathbf{0.268505}$, 95% Wald CI: **`[0.0270, 2.6719]`** (wide due to $d = 4$ events).

3. **Exact Schoenfeld ($r_i$) & Scaled Schoenfeld ($r_i^*$) Residuals ($d = 4, \widehat{\mathrm{Var}}(\hat{\beta}) = 1.374310$):**

   | Event ID | $t_i$ | $x_i$ | $|\mathcal{R}(t_i)|$ | $\bar{x}(t_i; \hat{\beta})$ | $r_i = x_i - \bar{x}$ | $r_i^* = d\,\widehat{\mathrm{Var}}\,r_i + \hat{\beta}$ |
   |---:|---:|---:|---:|---:|---:|---:|
   | 1 | `2` | `0` | `5` | `0.151826` | `-0.151826` | `-2.149511` |
   | 2 | `4` | `0` | `5` | `0.287118` | `-0.287118` | `-2.893245` |
   | 4 | `6` | `1` | `3` | `0.349386` | `+0.650614` | `+2.261698` |
   | 5 | `8` | `0` | `2` | `0.211670` | `-0.211670` | `-2.478490` |

   Exact balance check: $\sum_{i} r_i = \mathbf{0.000 \times 10^0}$.

4. **Stratified Cox PH by `sex` (Finite vs. Degenerate Risk Sets):**
   - In the 6-patient dataset, strata `F` at $t=6$ ($\mathcal{R}=\{4,6\}, x=[1,1]$) and `M` at $t=8$ ($\mathcal{R}=\{5\}, x=[0]$) have **zero covariate variance** — leaving only 2 informative risk sets (total $\mathcal{I}(0) = 0.444444$, monotone likelihood if unpenalized!).
   - Adding two patients — `(7, L=0, T=7, δ=1, x=1, M)` and `(8, L=0, T=9, δ=1, x=0, F)` — breaks degeneracy and converges in 5 NR iterations to $\hat{\beta}_{\text{strat}} = \mathbf{-0.549306}$, $\mathrm{SE} = \mathbf{0.921781}$, $\widehat{\mathrm{HR}}_{\text{strat}} = \mathbf{0.577350}$, $\ell_p^{\text{strat}} = -5.075544$.

---

## `28.Q` Worked Q&A & "Watch Out!" Pitfall Box

> **Watch Out! — Top Clinical Biostatistics, R & Wearables Pitfalls (`M28`)**
> 1. **Reporting `OR` as `RR` at high prevalence (`E-P0-44`):** At $p_0 = 50\%$, $\mathrm{OR} = 0.667$ is only a $20\%$ risk reduction ($\mathrm{RR} = 0.80$), *not* $33.3\%$! Use Zhang–Yu, modified Poisson, or marginal standardization when $p_0 > 10\%$.
> 2. **R `cut()` defaults (`E-P0-44`, `E-P0-45`):** Default `right = TRUE` turns `55` into `"<55"`, `65` into `"55-64"`, and drops exact `0` / `45.0`! Always specify `right = FALSE, include.lowest = TRUE` and isolate HES infants (`STARTAGE >= 7000`).
> 3. **Silent `NA` corruption in `aggregate()` & `pmin()` (`E-P0-45`):** Omitting `na.rm = TRUE` flips a patient's earliest CVD date to `NA`, turning true cases into non-cases!
> 4. **Phantom `NA` rows (`dat[cond, ]`):** Always wrap logical subsetting with `which(cond)` (or use `dplyr::filter`).
> 5. **Defunct `dplyr::funs()` & `ggplot2` `size=` (`E-P0-45`, `E-P1-06`):** Use `across()` and `linewidth =`.
> 6. **`scale_y_continuous(limits = ...)` vs. `coord_cartesian()` (`E-P0-45`):** `limits=` silently deletes outliers before computing boxplots, shrinking IQR by **$37\%$** in our example!
> 7. **Spark `.collect().isin()` driver crash (`E-P0-45`):** Always filter ~100k IDs via a distributed `left_semi` join, never collecting IDs to the driver.
> 8. **Binary ZIP tails & failed SHA-256 sums (`E-P0-02`, `E-P0-04`):** Strip `PK\x07\x08...` tails from all 8 `C4M3/*.Rmd` files and treat `COVID-MS/SHA256SUMS.txt` as untrusted.

### End-of-Chapter Questions & Fully Worked Solutions

**Q1. (Zhang–Yu Conversion)** A logistic regression in a high-prevalence cohort ($p_0 = 0.40$) yields $\widehat{\mathrm{OR}} = 0.50$. Compute the corresponding true $\mathrm{RR}$ and relative risk reduction, and quantify the bias of claiming `(1 - OR)*100%`.
- **Answer:** $\mathrm{RR} = \frac{0.50}{(1 - 0.40) + 0.40(0.50)} = \frac{0.50}{0.80} = \mathbf{0.625000}$ (**$37.50\%$** true reduction). Claiming `(1 - 0.50)*100% = 50.00%` overstates the reduction by $12.5$ percentage points (**$33.3\%$ relative inflation**).

**Q2. (Distinct vs. Entropy $\ell$-Diversity)** Why can an equivalence class pass distinct $\ell = 2$-diversity while still leaking sensitive medical information?
- **Answer:** Distinct diversity counts only unique labels. If 99 patients in a class have `HIV-positive` and 1 has `Flu`, distinct $\ell = 2$ holds, yet an attacker guesses `HIV-positive` with $99\%$ confidence! **Entropy $\ell$-diversity** ($\exp(H) \ge \ell$) catches this skew (even in our small $n=3$ example with `[CVD, Diabetes, CVD]`, $\exp(H) = 1.89 < 2.0$).

**Q3. (HES `STARTAGE` Infant Encoding)** In NHS `artificial_hes_apc_0102.csv`, what happens if you run `cut(STARTAGE, breaks = c(0, 55, 65, 120))` on all 10,000 rows?
- **Answer:** `STARTAGE` codes infants $<1$ year as integers `7001`–`7007` (`>= 7000`), which fall outside `[0, 120]` and become `NA` — silently dropping **`839` infant episodes** (`69` CHD-coded episodes, **`58` unique infant CHD patients**). Additionally, `right = TRUE` shifts `116` rows at age `55` into `"< 55"` and `133` rows at age `65` into `"55-64"`.

**Q4. (UKB 90% Censoring Rule)** Monthly inpatient record counts for the three preceding months are `[120, 118, 122]`. Determine whether subsequent months with `105` and `112` records pass the UK Biobank censoring completeness rule.
- **Answer:** Preceding 3-month mean $= 120.00$; threshold $= 0.90 \times 120.00 = \mathbf{108.00}$. The month with `105` records **fails** ($105 \le 108$, censored at the prior month's end); `112` records **passes** ($112 > 108$).

**Q5. (Why `aggregate(..., min)` Without `na.rm = TRUE` Breaks Incidence)** Suppose participant `eid = 1042` has two CVD hospital rows: `[2019-03-10, NA]`. Compare `min(dates)` vs. `min(dates, na.rm = TRUE)`.
- **Answer:** `min(dates)` returns `NA` $\implies$ `ind_hes_cvd` becomes `FALSE` $\implies$ participant `1042` is **neither excluded as prevalent nor counted as incident CVD**! Adding `na.rm = TRUE` correctly returns `2019-03-10`.

**Q6. (5-Second Epochs per Week)** How many 5-second summary epochs exist in a 7-day Axivity AX3 recording, and in Doherty et al.'s minimum 3-day valid wear requirement?
- **Answer:** 7 days $= 7 \times 24 \times 3600 / 5 = \mathbf{120{,}960}$ epochs; 3 days $= 3 \times 24 \times 3600 / 5 = \mathbf{51{,}840}$ epochs.

**Q7. (Left Truncation & Immortal-Time Bias)** In an age-as-timescale Cox model, why must a participant enrolled at age `62` be excluded from the risk set at age `55`?
- **Answer:** Because the cohort only observes individuals who survived CVD-free until enrolment at `62`, counting them as "at risk" at age `55` guarantees zero events in `[55, 62)` — artificially inflating event-free person-time and biasing hazards downward (**immortal-time bias**). Use `Surv(age_entry_days, age_exit_days, ind_inc_cvd)`.

**Q8. (Continuous Cox Coefficient)** A fitted Cox PH model reports $\hat{\beta} = -0.025$ per `1 mg` increase in average acceleration. Compute the $\mathrm{HR}$ for a `+10 mg` increase.
- **Answer:** $\mathrm{HR}(+10\text{ m}g) = \exp(10 \times (-0.025)) = \exp(-0.250) = \mathbf{0.778801}$ (a **$22.1\%$ lower hazard**).

**Q9. (Zero Cell in $2 \times 2$ OR)** Compute the crude sample OR and the Haldane–Anscombe ($+0.5$) corrected OR for $\begin{pmatrix} 5 & 5 \\ 0 & 10 \end{pmatrix}$.
- **Answer:** Crude OR $= (5 \times 10)/(5 \times 0) = \infty$ (undefined). Adding $+0.5$ to every cell gives $\widehat{\mathrm{OR}}_{\text{HA}} = \frac{5.5 \times 10.5}{5.5 \times 0.5} = \mathbf{21.0000}$ (also consider Fisher's exact test and exact conditional CI!).

**Q10. (BMI: Confounder vs. Mediator)** Explain why `rap_wearables` NB4 runs Cox models both *without* and *with* BMI, and what happens if BMI is actually a mediator when adjusting for it.
- **Answer:** If BMI precedes and causes both lower activity and higher CVD (**confounder**), omitting BMI biases the activity $\mathrm{HR}$ away from $1$. Conversely, if activity reduces BMI and thereby lowers CVD (**mediator**), adjusting for BMI blocks the indirect causal pathway (**overadjustment bias**), leaving only the direct effect and attenuating the total $\mathrm{HR}$ toward $1$.

---

## Companion Lab (`L38`) — Clinical RMarkdown & UKB Wearables Survival Pipeline (**JupyterLab R Kernel**)

- **Primary Sources:** `MSt-Healthcare-Data-Science/{C4M3 syntax, Introduction to R, M2 practical, RMarkdown template}/*`, `rap_wearables/{1_Extract_Data.ipynb, 2_Further_Prep_in_R.Rmd, 3_Explore_Accelerometer_Data.Rmd, 4_Disease_Association_Analysis.Rmd}`
- **Standardized Platform (`E-P2-05`):** **PySpark/`dxdata` (Milestone 3 only)** + **R in JupyterLab (R kernel)** (`tidyverse`, `data.table`, `ggplot2`, `survival`, `table1`, `knitr`, `DT`, `plotly`, `readxl`, `readr`, `sandwich`).
- **Environment Note:** Neither `Rscript` nor PySpark/`dxdata` is installed on this offline VM. Python stdlib helpers (ZIP-tail stripper, synthetic UKB-schema generator) are syntax- and logic-verified in Python 3.12; PySpark and R runtime execution is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
- **Errata Resolved:** `E-P0-02`, `E-P0-04`, `E-P0-44`, `E-P0-45`, `E-P1-06`, `E-P1-12`, `E-P2-05`, `E-P2-06`, `E-P2-08`, `E-P2-14`.

### Step-by-Step Milestones

1. **Milestone 1 — Strip Corrupted `C4M3/*.Rmd` ZIP Tails & Run Clean HES CHD Summary (`E-P0-02`, `E-P0-44`):**
   - Run `strip_rmd_zip_tails()` on all 8 `C4M3 syntax/*.Rmd` files to strip trailing `PK\x07\x08` binary bytes (`28,349 B` total).
   - Fix `DT` install check (`requireNamespace("DT")`), replace curly quotes, and summarize NHS `artificial_hes_apc_0102.csv` CHD (`I20`–`I25`) episodes using `ADMIDATE`-sorted deduplication, `right = FALSE, include.lowest = TRUE`, and an explicit `"Infant (<1 year)"` bucket (`STARTAGE >= 7000`).
   - *Expected check:* `743` unique CHD patients total (`58` infants, `380` Young, `84` Middle, `218` Old, `3` Unknown) — vs. `685` in the buggy script!
2. **Milestone 2 — `CVD_Practical` Cleaning, Testing & Adjusted `RR` (`E-P0-44`):**
   - Apply paired plausibility bounds (`weight` `[30,300]`, `ap_hi` `[70,250]`, `ap_lo` `[40,150]`, `ap_hi > ap_lo` $\to$ `NA`), fix `results = 'asis'` for loop `kable()`, use `full_join` so `height` is retained, run Welch's *t*, $\chi^2$/Fisher exact, and conditional MLE OR.
   - Refit `C4M3 5.4` reporting **OR** honestly (never `(1 - OR)*100%` as risk reduction at $\sim 50\%$ prevalence!) plus a modified Poisson sensitivity estimate of adjusted **RR**.
3. **Milestone 3 — Fixed PySpark Extraction or Synthetic UKB-Schema Fallback (`E-P0-45`, `E-P1-06`):**
   - On UKB RAP: replace `distutils.version.LooseVersion` with numeric tuple sorting, add `None` guard on `find_field`, expand `dateepiimp` to `coalesce(epistart, admidate, epiend, disdate)`, replace `.collect().isin()` with a distributed **`left_semi` join**, and anchor destinations with `/users/<user_name>/`.
   - Non-RAP readers: generate the 4 synthetic UKB-schema CSVs (`participant`, `hes`, `death`, `death_cause`) using the pure-Python stdlib generator below.
4. **Milestone 4 — `2_Further_Prep_in_R`: Incident CVD & Dual Timescales (`E-P0-45`):**
   - Add `na.rm = TRUE` (with empty-vector `as.Date(NA)` guard) in `aggregate(..., min)` and `pmin(...)`; anchor regex to `"^I2[0-5]|^I6"`; wrap logical subsetting in `which()`; recode `"Do not know"` in `alcohol` to `NA`; optionally restrict deaths to primary cause (`level == 1`).
   - *Expected check:* `all.equal(age_exit_days, age_exit_days2)` is `TRUE`, zero phantom `NA` rows, and participant with `[2019-03-10, NA]` HES dates is correctly flagged as CVD!
5. **Milestone 5 — `3_Explore_Accelerometer_Data`: Modern Tidyverse & Unclipped Boxplots (`E-P0-45`, `E-P1-06`):**
   - Replace defunct `dplyr::funs()` with `across()`, change `cut(..., breaks = c(45,55,65,75,80))` to `right = FALSE, include.lowest = TRUE` (retaining exact age `45.0`), replace `scale_y_continuous(limits = ...)` with **`coord_cartesian(ylim = ...)`**, and fix copy-pasted plot titles & `"Cumulative"` spelling.
6. **Milestone 6 — `4_Disease_Association_Analysis`: Cox PH, `cox.zph`, `strata(sex)` & Forest Plot (`E-P1-06`, `E-P2-05`):**
   - Run both time-on-study and left-truncated age-as-timescale `coxph()` models, inspect `cox.zph()`, stratify `strata(sex)`, render forest plot using `linewidth =` (not deprecated `size =`), and run the BMI confounder-vs.-mediator sensitivity model extracting HRs dynamically (no hardcoded `"0.64 to 0.72"`).

---

### `L38` Separate `SOLUTIONS` & Verification Check `[RUNTIME UNVERIFIED — offline VM]`

#### Part A — Pure-Python Stdlib Utilities (ZIP-Tail Stripper + Synthetic UKB Generator) & Fixed PySpark Snippet

```python
"""L38 Python Helpers — ZIP-Tail Stripper, Synthetic UKB CSV Generator & PySpark Fix.

Fixes: E-P0-02, E-P0-45, E-P1-06.
Stdlib helpers verified locally; PySpark/dxdata snippet: [RUNTIME UNVERIFIED — offline VM].
"""

import csv
import os
import random
import re
from datetime import date, timedelta
from typing import Dict, List, Tuple


def strip_rmd_zip_tails(src_dir: str, dst_dir: str) -> List[Tuple[str, int, int]]:
    """Strip trailing binary ZIP bytes (PK\\x07\\x08 / PK\\x03\\x04) from C4M3/*.Rmd (E-P0-02)."""
    os.makedirs(dst_dir, exist_ok=True)
    report: List[Tuple[str, int, int]] = []
    for fname in sorted(os.listdir(src_dir)):
        if not fname.endswith(".Rmd"):
            continue
        with open(os.path.join(src_dir, fname), "rb") as fh:
            raw = fh.read()
        cut_idx = raw.find(b"PK\x07\x08")
        if cut_idx == -1:
            cut_idx = raw.find(b"PK\x03\x04")
        clean_bytes = raw[:cut_idx] if cut_idx != -1 else raw
        tail_len = len(raw) - len(clean_bytes)
        # Guarantee valid UTF-8 after stripping binary garbage
        clean_text = clean_bytes.decode("utf-8")
        with open(os.path.join(dst_dir, fname), "w", encoding="utf-8", newline="\n") as out:
            out.write(clean_text)
        report.append((fname, len(clean_bytes), tail_len))
    return report


def generate_synthetic_ukb_csvs(out_dir: str, n: int = 200, seed: int = 42) -> Dict[str, str]:
    """Create tiny synthetic UKB-schema CSVs so non-RAP readers can run L38 end-to-end."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    centres = ["Oxford", "Leeds", "Cardiff", "Edinburgh"]
    months = ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December"]

    p_path = os.path.join(out_dir, "participant_wacc_data.csv")
    h_path = os.path.join(out_dir, "hes_wacc_data.csv")
    d_path = os.path.join(out_dir, "death_wacc_data.csv")
    dc_path = os.path.join(out_dir, "death_cause_wacc_data.csv")

    with open(p_path, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow([
            "eid", "sex", "year_birth", "month_birth", "ethnicity_raw", "ukb_assess_cent",
            "date_baseline", "date_inst_1", "date_inst_2", "date_lost_followup",
            "tdi_raw", "age_education_raw", "qualif_raw", "alcohol_raw", "smoking_raw", "BMI_raw",
            "self_report_cvd_baseline", "self_report_cvd_inst_1", "self_report_cvd_inst_2",
            "date_end_accel", "quality_good_wear_time", "Wear duration overall",
            "quality_good_calibration", "clips_before_cal", "clips_after_cal", "total_reads",
            "overall_activity", "Fraction acceleration <= 1 milli-gravities",
            "Fraction acceleration <= 300 milli-gravities",
        ])
        for i in range(1, n + 1):
            eid = 1000000 + i
            yb = rng.randint(1936, 1970)  # Includes exact age ~45 boundary
            d_end = date(2015, 1, 1) + timedelta(days=rng.randint(0, 180))
            w.writerow([
                eid, rng.choice(["Female", "Male"]), yb, rng.choice(months),
                rng.choice(["British", "Indian", "Prefer not to answer"]), rng.choice(centres),
                "2009-06-01", "", "", "", round(rng.uniform(-4, 5), 2),
                rng.choice(["16", "18", "Do not know"]),
                rng.choice(["College or University degree", "A levels/AS levels or equivalent"]),
                rng.choice(["Once or twice a week", "Daily or almost daily", "Do not know"]),
                rng.choice(["Never", "Previous", "Current"]), round(rng.uniform(19, 36), 1),
                "None of the above", "", "", d_end.isoformat(),
                "Yes", round(rng.uniform(4.5, 6.9), 2), "Yes",
                rng.randint(0, 50), rng.randint(0, 50), 100000,
                round(rng.uniform(12.0, 55.0), 2), 0.12, 0.99,
            ])

    with open(h_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "eid", "dnx_hesin_id", "dnx_hesin_diag_id", "dateepiimp",
            "ins_index", "arr_index", "level", "diag_icd9", "diag_icd9_nb",
            "diag_icd10", "diag_icd10_nb",
        ])
        for i in range(1, n + 1):
            if rng.random() < 0.18:
                eid = 1000000 + i
                ev_dt = date(2016, 1, 1) + timedelta(days=rng.randint(0, 1400))
                w.writerow([eid, f"H{i}", f"D{i}a", ev_dt.isoformat(), 0, 0, 1, "", "", "I219", ""])
                # Deliberate NA episode date to test na.rm=TRUE regression guard (E-P0-45)!
                if i % 5 == 0:
                    w.writerow([eid, f"H{i}b", f"D{i}b", "", 1, 0, 1, "", "", "I251", ""])

    with open(d_path, "w", newline="", encoding="utf-8") as fd, \
         open(dc_path, "w", newline="", encoding="utf-8") as fdc:
        wd, wdc = csv.writer(fd), csv.writer(fdc)
        wd.writerow(["eid", "ins_index", "date_of_death"])
        wdc.writerow(["eid", "level", "cause_icd10"])
        for i in range(1, n + 1):
            if rng.random() < 0.06:
                eid = 1000000 + i
                dd = date(2017, 1, 1) + timedelta(days=rng.randint(0, 1000))
                wd.writerow([eid, 0, dd.isoformat()])
                wdc.writerow([eid, 1, rng.choice(["I219", "C349"])])

    return {"participant": p_path, "hes": h_path, "death": d_path, "death_cause": dc_path}


def _natural_field_key(name: str) -> Tuple[int, ...]:
    """Python 3.12-safe replacement for removed distutils.version.LooseVersion (E-P1-06)."""
    return tuple(int(tok) for tok in re.findall(r"\d+", name))


def extract_ukb_rap_fixed(participant, hesin, hesin_diag, death, death_cause, field_list: List[str]):
    """Reference PySpark extraction using left_semi join & 4-step dateepiimp (E-P0-45).

    Runtime execution requires DNAnexus UKB RAP Spark + dxdata: [RUNTIME UNVERIFIED — offline VM].
    """
    from pyspark.sql.functions import coalesce, concat_ws

    # Guard against None from find_field (NB1 C20)
    field_objects = [participant.find_field(name=name) for name in field_list]
    valid_names = [f.name for f in field_objects if f is not None]
    participant_df = participant.retrieve_fields(names=valid_names, coding_values="replace")
    participant_wacc = participant_df.filter(participant_df.date_end_accel.isNotNull())
    for col in ("qualif_raw", "self_report_cvd_baseline", "self_report_cvd_inst_1", "self_report_cvd_inst_2"):
        if col in participant_wacc.columns:
            participant_wacc = participant_wacc.withColumn(col, concat_ws("|", col))

    # UKB documented 4-step episode date imputation (NB1 C38)
    hesin_df = hesin.retrieve_fields().withColumn(
        "dateepiimp",
        coalesce("epistart", "admidate", "epiend", "disdate"),
    )
    hes_df = hesin_df.join(
        hesin_diag.retrieve_fields(),
        on=["eid", "ins_index", "dnx_hesin_id"],
        how="left_outer",
    )

    # Distributed left_semi join (NEVER .collect() ~100k IDs to driver! E-P0-45)
    wacc_eids = participant_wacc.select("eid").distinct()
    hes_wacc = hes_df.join(wacc_eids, on="eid", how="left_semi")
    death_wacc = death.retrieve_fields().join(wacc_eids, on="eid", how="left_semi")
    death_cause_wacc = death_cause.retrieve_fields().join(wacc_eids, on="eid", how="left_semi")
    return participant_wacc, hes_wacc, death_wacc, death_cause_wacc
```

#### Part B — Fixed R Pipeline (JupyterLab R Kernel) `[RUNTIME UNVERIFIED — offline VM]`

```r
# L38 Reference R Solutions — JupyterLab (R kernel) [RUNTIME UNVERIFIED — offline VM]
# Fixes: E-P0-44, E-P0-45, E-P1-06, E-P2-05, E-P2-14.

# ---- Safe package loader (fixes 4x DT->knitr install bug, E-P0-44) ----
ensure_pkgs <- function(pkgs) {
  missing_pkgs <- pkgs[!vapply(pkgs, requireNamespace, logical(1), quietly = TRUE)]
  if (length(missing_pkgs) > 0) {
    install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
  }
  invisible(lapply(pkgs, library, character.only = TRUE))
}

ensure_pkgs(c("data.table", "dplyr", "ggplot2", "survival", "table1", "knitr", "readr"))
Sys.setlocale("LC_TIME", "C")  # Locale-safe %B month parsing (E-P0-45)

# ---- Milestone 1: Fixed C4M3 5.9 NHS HES CHD Summary (E-P0-44) ----
summarise_hes_chd <- function(hes_csv_path) {
  hes <- readr::read_csv(hes_csv_path, show_col_types = FALSE)
  chd_codes <- c("I20", "I21", "I22", "I23", "I24", "I25")
  hes %>%
    dplyr::filter(dplyr::if_any(dplyr::starts_with("DIAG_"), ~ .x %in% chd_codes)) %>%
    dplyr::arrange(ADMIDATE) %>%                       # Deterministic earliest episode
    dplyr::filter(!duplicated(PSEUDO_HESID)) %>%
    dplyr::mutate(
      age_group = dplyr::case_when(
        STARTAGE >= 7000 ~ "Infant (<1 year)",         # Retains 839 infant codes!
        STARTAGE >= 0 & STARTAGE < 120 ~ as.character(
          cut(
            STARTAGE,
            breaks = c(0, 55, 65, 120),
            right = FALSE,
            include.lowest = TRUE,
            labels = c("Young (0-54 years)", "Middle aged (55-64 years)", "Old (65-119 years)")
          )
        ),
        TRUE ~ "Unknown/Other"
      )
    ) %>%
    dplyr::count(age_group, name = "N")
}

# ---- Milestone 2: Safe OR vs Zhang-Yu RR helper (fixes C4M3 5.4, E-P0-44) ----
or_to_rr_zhang_yu <- function(or_val, p0) {
  or_val / ((1 - p0) + p0 * or_val)
}

# ---- Milestone 4: Fixed rap_wearables NB2 first-CVD & censoring (E-P0-45) ----
safe_min_date <- function(x) {
  x <- x[!is.na(x)]
  if (length(x) == 0L) as.Date(NA) else min(x)
}

prep_ukb_cvd_cohort <- function(data_dir) {
  dat <- data.table::fread(file.path(data_dir, "participant_wacc_data.csv"), data.table = FALSE)
  dat_hes <- data.table::fread(file.path(data_dir, "hes_wacc_data.csv"), data.table = FALSE)
  dat_death <- data.table::fread(file.path(data_dir, "death_wacc_data.csv"), data.table = FALSE)
  dat_death_cause <- data.table::fread(file.path(data_dir, "death_cause_wacc_data.csv"), data.table = FALSE)

  dat$date_end_accel <- as.Date(dat$date_end_accel, format = "%Y-%m-%d")
  dat$date_lost_followup <- as.Date(dat$date_lost_followup, format = "%Y-%m-%d")
  dat_hes$date_hes <- as.Date(dat_hes$dateepiimp, format = "%Y-%m-%d")
  dat_death$date_death <- as.Date(dat_death$date_of_death, format = "%Y-%m-%d")
  dat_death <- dat_death[which(dat_death$ins_index == 0), ]

  # Anchored ICD-10 / ICD-9 regexes (E-P0-45)
  icd10_pat <- "^I2[0-5]|^I6"
  icd9_pat  <- "^41[0-4]|^43[0-8]"
  rel_mask <- grepl(icd10_pat, dat_hes$diag_icd10) | grepl(icd9_pat, dat_hes$diag_icd9)
  dat_hes_rel <- dat_hes[which(rel_mask), c("eid", "date_hes")]

  # NA-safe earliest CVD date (prevents NA poisoning! E-P0-45)
  hes_first <- stats::aggregate(date_hes ~ eid, data = dat_hes_rel, FUN = safe_min_date, na.action = stats::na.pass)
  colnames(hes_first) <- c("eid", "date_hes_first_cvd")
  hes_first$date_hes_first_cvd <- as.Date(hes_first$date_hes_first_cvd, origin = "1970-01-01")
  dat <- merge(dat, hes_first, by = "eid", all.x = TRUE)

  dat$ind_hes_cvd <- !is.na(dat$date_hes_first_cvd)
  dat$ind_inc_hes_cvd <- dat$ind_hes_cvd & (dat$date_hes_first_cvd > dat$date_end_accel)
  dat$ind_prev_hes_cvd <- dat$ind_hes_cvd & (dat$date_hes_first_cvd <= dat$date_end_accel)

  dat <- merge(dat, dat_death[, c("eid", "date_death")], by = "eid", all.x = TRUE)
  dat$ind_died <- !is.na(dat$date_death)

  # QC with which() (eliminates phantom NA rows! E-P0-45)
  dat <- dat[which(
    dat$quality_good_calibration == "Yes" &
    dat$clips_before_cal < 0.01 * dat$total_reads &
    dat$clips_after_cal < 0.01 * dat$total_reads &
    dat$quality_good_wear_time == "Yes" &
    dat$overall_activity < 100 &
    !dat$ind_prev_hes_cvd
  ), ]

  # Age & country censoring dates (Dec 2022 UKB release rule)
  dat$approx_dob <- as.Date(paste(dat$year_birth, dat$month_birth, "15", sep = "-"), format = "%Y-%B-%d")
  dat$age_entry_days <- as.numeric(difftime(dat$date_end_accel, dat$approx_dob, units = "days"))
  dat$age_entry_years <- dat$age_entry_days / 365.25
  dat$alcohol <- dplyr::na_if(dat$alcohol_raw, "Do not know")
  dat$alcohol <- dplyr::na_if(dat$alcohol, "Prefer not to answer")

  dat$date_cens <- as.Date("2021-09-30")
  dat$date_cens[dat$ukb_assess_cent %in% c("Cardiff", "Wrexham", "Swansea")] <- as.Date("2018-02-28")
  dat$date_cens[dat$ukb_assess_cent %in% c("Edinburgh", "Glasgow")] <- as.Date("2021-07-31")
  dat$date_cens <- pmin(dat$date_cens, dat$date_lost_followup, na.rm = TRUE)
  dat <- dat[which(dat$date_cens >= dat$date_end_accel), ]
  dat$date_cens[dat$ind_died] <- pmin(dat$date_cens[dat$ind_died], dat$date_death[dat$ind_died], na.rm = TRUE)

  dat$date_fu <- dat$date_cens
  inc_idx <- which(dat$ind_inc_hes_cvd)
  dat$date_fu[inc_idx] <- pmin(dat$date_hes_first_cvd[inc_idx], dat$date_fu[inc_idx], na.rm = TRUE)

  # Primary underlying CVD death (level == 1, E-P0-45)
  ids_death_cvd <- dat_death_cause$eid[which(dat_death_cause$level == 1 & grepl(icd10_pat, dat_death_cause$cause_icd10))]
  dat$ind_inc_cvd <- (dat$ind_inc_hes_cvd & dat$date_hes_first_cvd == dat$date_fu) |
                     (dat$eid %in% ids_death_cvd & dat$ind_died & dat$date_fu == dat$date_death)

  dat$fu_time <- as.numeric(difftime(dat$date_fu, dat$date_end_accel, units = "days"))
  dat$age_exit_days <- dat$age_entry_days + dat$fu_time
  stopifnot(isTRUE(all.equal(dat$age_exit_days, as.numeric(difftime(dat$date_fu, dat$approx_dob, units = "days")))))

  # Derived columns required by fit_cox_and_forest() (upstream NB4:44,60)
  dat$BMI <- as.numeric(dat$BMI_raw)
  dat$overall_activity_quarters <- cut(
    dat$overall_activity,
    breaks = stats::quantile(dat$overall_activity, probs = seq(0, 1, 0.25), na.rm = TRUE),
    include.lowest = TRUE,
    labels = c("Quarter 1", "Quarter 2", "Quarter 3", "Quarter 4")
  )
  dat
}

# ---- Milestones 5 & 6: Modern NB3 summary/boxplot & NB4 Cox PH forest plot ----
make_age_cat_and_plot <- function(dat) {
  dat$age_cat <- cut(
    dat$age_entry_years,
    breaks = c(45, 55, 65, 75, 80),
    right = FALSE,
    include.lowest = TRUE,                     # Retains exact age 45.0! (E-P0-45)
    labels = c("45-54", "55-64", "65-74", "75-80")
  )
  # Modern dplyr across() replacing defunct funs() (E-P0-45)
  age_means <- dat %>%
    dplyr::group_by(age_cat, sex) %>%
    dplyr::summarise(dplyr::across(overall_activity, ~ mean(.x, na.rm = TRUE)), .groups = "drop")

  p_box <- ggplot2::ggplot(dat, ggplot2::aes(x = age_cat, y = overall_activity)) +
    ggplot2::geom_boxplot(outlier.shape = NA) +
    ggplot2::coord_cartesian(ylim = c(0, stats::quantile(dat$overall_activity, 0.995, na.rm = TRUE))) +
    ggplot2::labs(title = "Acceleration by Age Group", x = "Age Group [years]", y = "Acceleration [mg]")
  list(age_means = age_means, boxplot = p_box)
}

fit_cox_and_forest <- function(dat) {
  # Dual-timescale Cox PH + sex stratification + separate BMI sensitivity (NB4:119,246)
  f_primary <- survival::coxph(
    survival::Surv(fu_time, ind_inc_cvd) ~ overall_activity_quarters + age_entry_years + strata(sex),
    data = dat
  )
  f_bmi_sens <- survival::coxph(
    survival::Surv(fu_time, ind_inc_cvd) ~ overall_activity_quarters + age_entry_years + strata(sex) + BMI,
    data = dat
  )
  f_age <- survival::coxph(
    survival::Surv(age_entry_days, age_exit_days, ind_inc_cvd) ~ overall_activity_quarters + strata(sex),
    data = dat
  )
  ph_check <- survival::cox.zph(f_primary)
  est_primary <- exp(cbind(HR = stats::coef(f_primary), stats::confint(f_primary)))
  est_bmi <- exp(cbind(HR = stats::coef(f_bmi_sens), stats::confint(f_bmi_sens)))
  df_plot <- data.frame(
    term = rownames(est_primary),
    HR = est_primary[, 1],
    lo = est_primary[, 2],
    hi = est_primary[, 3],
    stringsAsFactors = FALSE
  )
  p_forest <- ggplot2::ggplot(df_plot, ggplot2::aes(x = HR, y = term)) +
    ggplot2::geom_vline(xintercept = 1, linewidth = 0.8) +                # Modern linewidth= (E-P1-06)
    ggplot2::geom_errorbar(ggplot2::aes(xmin = lo, xmax = hi), width = 0, linewidth = 0.75) +
    ggplot2::geom_point(size = 3.5, shape = 15) +
    ggplot2::scale_x_continuous(trans = "log") +
    ggplot2::theme_classic()
  list(
    model_primary = f_primary,
    model_bmi_sens = f_bmi_sens,
    model_age = f_age,
    ph_check = ph_check,
    hr_primary = est_primary,
    hr_bmi_sens = est_bmi,
    forest = p_forest
  )
}
```

---

## Editorial & Errata Appendix

### A. Primary Sources Read vs. `[UNVERIFIED / SKIPPED]`

| Repository | Total Files | Read / Audited (Exact Counts) | Skipped (`[UNVERIFIED / SKIPPED]`) |
|---|---:|---|---|
| `MSt-Healthcare-Data-Science` | **64** | **28 readable source/doc files** (12 `.Rmd` incl. all 8 `C4M3 syntax/*.Rmd` ZIP-tail-stripped, 8 `.md`, 8 `.txt`) + **2 knitted `.html` verified** + **1 `.pdf`** (`rmarkdown-cheatsheet.pdf`, 2 pp, 0 scanned) + **5 tabular files audited** (`artificial_hes_apc_0102.csv` parsed in full; `GDSI_OpenDataset_Final.csv` SHA-256 verified) | **28 remaining HES artificial CSVs** skipped for row content (schema identical to audited `apc_0102` / `ae_1516`) |
| `rap_wearables` | **11** | **11 / 11 readable read** (`1_Extract_Data.ipynb` [57 cells], `2_Further_Prep_in_R.Rmd` [580 L], `3_Explore_Accelerometer_Data.Rmd` [407 L], `4_Disease_Association_Analysis.Rmd` [290 L], `README.md`, `cdt_instructions.md`, `LICENCE.md`, `candidate_field_list.txt`, `requirements-notebook-1.txt`, `requirements-notebooks-2-to-4.txt`, `.gitignore`) | **0 skipped** (raw UKB `.cwa`/tabular datasets require authorized DNAnexus RAP access; synthetic fallback provided in `L38`) |

### B. Errata Resolution Register

| Erratum ID | Source & Exact Location | Resolution in Chapter 28 |
|---|---|---|
| `E-P0-02` | `MSt/C4M3 syntax/ICE_Health_C4_M3_5.{2..9}*.Rmd` (8 files) | Verified exact byte splits (`6,565 B` UTF-8 text + `28,349 B` trailing `PK\x07\x08...` ZIP bytes); wrote `strip_rmd_zip_tails()` (**§28.1**, **`L38`**). |
| `E-P0-04` | `MSt/Datasets/COVID-MS/SHA256SUMS.txt` | Confirmed **3/3 hash mismatches** (`GDSI_OpenDataset_Final.csv`, `LICENSE.txt`, `README.txt`); flagged provenance warning (**§28.1**, **Worked Example `28.1`**). |
| `E-P0-44` | `MSt` (`C4M3 5.4:18-37`, `C4M3 5.9:22-28`, 4× `DT`→`knitr`) | Taught OR vs. RR + Zhang–Yu identity (`33.3%` vs. `20.0%` at $p_0=0.5$); fixed `cut(right=FALSE)` + `STARTAGE >= 7000` (`685` $\to$ `743` unique CHD patients); fixed `requireNamespace("DT")` (**§28.0–28.2**, **`L38`**). |
| `E-P0-45` | `rap_wearables` (`NB1` C42/C56, `NB2:143,150,216-241,291-293,366-378,470,480,506-510`, `NB3:178-180,188-274,302`) | Replaced Spark `.collect().isin()` with `left_semi` join & anchored `/users/<user_name>/`; added `na.rm=TRUE` (`safe_min_date`, `pmin`), `^I2[0-5]|^I6`, `which()`, `LC_TIME`, `level==1`; replaced `dplyr::funs()` with `across()`, `cut(right=FALSE, include.lowest=TRUE)`, `coord_cartesian()` (**§28.3**, **`L38`**). |
| `E-P1-06` | `rap_wearables` (`NB1` C14 `distutils`, `NB4:200-204` `size=`) | Replaced `LooseVersion` with numeric tuple sort key; replaced deprecated `ggplot2` `size=` with `linewidth=` (**§28.3–28.4**, **`L38`**). |
| `E-P1-12` | `rap_wearables` (absent raw ENMO/MVPA formulas) | Authored self-contained **ENMO & MVPA Prerequisite Bridge Box** (**§28.3**). |
| `E-P1-18` | `MSt` 28 skipped HES CSVs; absent external UKB RAP data | Logged as `[UNVERIFIED / SKIPPED]`; provided synthetic UKB-schema CSV generator (**`L38`**). |
| `E-P2-01`..`04` | Dataset licenses (`CDV`, `Heart Attack`, `COVID-MS`, `HES`, `rap_wearables`) | Documented conflicts & required attribution footers explicitly in **§C below**. |
| `E-P2-05` | `rap_wearables/4_Disease_Association_Analysis.Rmd:11` vs. `cdt_instructions.md:56` | Standardized all `M28`/`L38` R workflows on **JupyterLab (R kernel)**. |
| `E-P2-06` | `rap_wearables/requirements-notebooks-2-to-4.txt` | Noted file is a **Python** freeze (`dxdata`, `pyspark`, `pandas==0.25.3`, `numpy==1.18.5`), not R packages. |
| `E-P2-08` | `MSt/RMarkdown cheat sheets/rmarkdown-cheatsheet.pdf` (`0.2.50`, 2014) | Noted legacy cheat sheet; modern RMarkdown/Quarto + local fallback preferred. |
| `E-P2-09` | `CDV dataset/`, `'Dictionarry'`, `LICENSE.md` `# LISENCE` | Normalized prose; preserved literal upstream paths when citing. |
| `E-P2-14` | `MSt` (`C4M3 5.5/5.6`, `Intro to R` `gganimate`/static `size`), `COVID-MS` BMI > 30 label, `rap_wearables` `NB3` titles/`"Cummulative"`, `NB4` `"mg"`/garbled `"±2σ±2"`/hardcoded HRs | Documented and fixed in text and `L38`. |

### C. License & Provenance Attribution Footers
- **`MSt-Healthcare-Data-Science/Datasets/{CDV dataset, Heart Attack}` (`E-P2-01`):** Line 1 of `LICENSE.txt` states `CC0`, while the file body contains **CC BY-SA 4.0**; treated under the stricter **CC BY-SA 4.0** share-alike terms.
- **`MSt-Healthcare-Data-Science/Datasets/COVID-MS` (`E-P2-02`, `E-P0-04`):** `README.txt` states **CC BY 4.0**, while `LICENSE.txt` contains **CC BY-SA 4.0**; honored under **CC BY-SA 4.0**. All 3 digests in `SHA256SUMS.txt` fail verification.
- **`MSt-Healthcare-Data-Science/Datasets/HES artificial data` (`E-P2-03`):** © Crown copyright, **Open Government Licence v3.0 (`OGL v3.0`)** (source README mislabels as `"creative common licence"`; `ae/` lacks its own LICENSE file).
- **`rap_wearables` (`E-P2-04`):** *Copyright © 2022, University of Oxford* — **Academic Use Licence** (non-commercial academic/scholarly research only; attribution and Copyright Notice required wherever reproduced).

### D. Verification Environment Note
- **Offline VM constraint:** `Rscript`, `pyspark`, `dxdata`, and third-party Python/R libraries are not installed (`pip`/`apt` disabled). Every numerical result in Worked Examples `28.0`–`28.4` and `Q1`–`Q10`, plus the full parse of `artificial_hes_apc_0102.csv`, the 8 `C4M3/*.Rmd` ZIP-tail offsets, and the 3 `COVID-MS` SHA-256 mismatches, was verified in pure Python 3.12 stdlib against shallow clones of the two `M28` source repositories. Python lab blocks passed `ast.parse` and `py_compile`; R lab blocks were statically audited for balanced brackets and zero banned/deprecated APIs. Runtime execution of R and PySpark code is tagged **`[RUNTIME UNVERIFIED — offline VM]`**.
