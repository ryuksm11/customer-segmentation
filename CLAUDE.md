# CLAUDE.md — Customer Segmentation That Predicts Campaign Response

## Project goal

Build a customer segmentation for a retail firm that is **validated against real
marketing-campaign response**, not just described. The central claim the project
must earn:

> Segments discovered from demographics and purchasing behavior alone — with all
> campaign-response information held out — differ significantly in how customers
> actually responded to past campaigns, and can therefore guide where the next
> marketing dollar goes.

This is the *sharper* framing: response validation is the centerpiece, not an
appendix. A segmentation that is demographically tidy but shows **no** response
separation is a valid, reportable outcome — report it honestly rather than
massaging the pipeline until clusters "look" actionable (see Null-result fallback).

## Dataset

- Source: Customer Personality Analysis (`marketing_campaign.csv`, tab-separated),
  ~2,240 customers, ~29 columns. Provided by Dr. Omar Romero-Hernandez.
- Demographics: `Year_Birth`, `Education`, `Marital_Status`, `Income`, `Kidhome`,
  `Teenhome`, `Dt_Customer`.
- Behavior: `Recency`; spend `Mnt{Wines,Fruits,MeatProducts,FishProducts,SweetProducts,GoldProds}`;
  channel `Num{Web,Catalog,Store}Purchases`, `NumDealsPurchases`, `NumWebVisitsMonth`.
- **Held-out target signals (never used for clustering):** `AcceptedCmp1..5`,
  `Response`, `Complain`.

## Non-negotiables (the ethos)

1. **Honesty over embellishment.** No invented uplift metrics (e.g. "+X% ROI").
   The project has no experiment, so causal/lift claims are off-limits. Claim only
   what the analysis supports: existence, stability, and *association* with response.
2. **Statistical justification at every step.** Every choice — k, PCA vs no-PCA,
   distance metric, scaling, significance threshold — is decided on reported
   evidence, saved as a figure or logged number. When validity indices disagree,
   reconcile in writing; never silently pick the convenient answer.
3. **Surface data-quality traps in the open.** The audit is a feature of the
   writeup, not boilerplate to hide.
4. **Reproducible.** Single `random_state` from config threaded everywhere; pinned
   `requirements.txt`; deterministic pipeline run via `python main.py`.
5. **Responsible use.** Segmentation uses demographic attributes (marital status,
   children, education, income) for marketing targeting. Add a short responsible-use
   note in the README acknowledging fairness limits; do not frame segments in
   stereotyping language.

## Build process

Build in **stages, pausing for review after each** — do not run straight through.
Each stage is a review gate; the reviewer confirms before the next begins.

- Stage 0: scaffold (structure, pinned `requirements.txt`, `.gitignore`,
  `config/config.yaml`, `src/config.py`)
- Stage 1: `src/data.py` (load + audit + clean)
- Stage 2: `src/features.py` (engineer + scale + encode; drop response columns)
- Stage 3: `src/clustering.py` (tendency → k-selection → PCA decision → fit → stability)
- Stage 4: `src/validation.py` (response association)
- Stage 5: `src/profiling.py`, `src/viz.py`, `main.py`, `reports/findings.md`

Progress is tracked in the **Build checklist** section at the end of this file.

## Structure

```
config/config.yaml   # all knobs
src/config.py        # load + validate config, expose typed settings
src/data.py          # load_raw, audit, clean
src/features.py      # engineer + scale + encode; DROPS response columns here
src/clustering.py    # tendency, select_k, pca_decision, fit, stability
src/validation.py    # re-joins response cols, tests association
src/profiling.py     # profiles + value estimate + strategy inputs
src/viz.py           # all plots -> reports/figures/
main.py              # orchestrates end to end, writes reports/findings.md
tests/               # feature-engineering + cleaning unit tests
```

## Pipeline stages

### 1. Load & audit (`src/data.py`)
- Read the tab-separated file. Do not assume comma delimiter.
- Audit and **log every issue found and the fix applied**:
  - Constant columns `Z_CostContact`, `Z_Revenue` -> drop (zero variance).
  - `Income`: ~24 missing values (decide + justify impute vs drop; report count);
    extreme outlier(s) (e.g. 600000+) -> cap or remove with stated rule.
  - `Year_Birth`: impossible values implying age >~100 -> remove with stated cutoff.
  - `Marital_Status`: junk categories ("YOLO", "Absurd", "Alone") -> map/consolidate
    into valid classes with a documented mapping.
  - `Dt_Customer`: parse to date for tenure.
- Output a short audit table (rows affected per issue) for the writeup.

### 2. Feature engineering, scaling & encoding (`src/features.py`)
Ground features in marketing logic, not convenience:
- **Recency**: given.
- **Frequency**: total purchases across channels.
- **Monetary**: total spend; also per-category share-of-wallet.
- **Tenure**: days since `Dt_Customer`.
- **Household**: `Kidhome + Teenhome`, plus a living-with-partner flag from marital.
- **Channel mix**: web / catalog / store shares; deal-sensitivity share.
- **Engagement**: `NumWebVisitsMonth` relative to web purchases (browser vs buyer).
  Guard the ratio against division by zero (0 web purchases) with a defined rule;
  cover this edge case in tests.
- **Skew & scaling (important):** monetary/income features are right-skewed with
  outliers. Apply `log1p` to monetary features, then scale. Prefer `RobustScaler`
  (or justify `StandardScaler`) so heavy spenders don't dominate distance. Scaling
  happens before PCA/clustering; state the choice.
- **Encoding**: ordinal map for `Education`; nominal handling for `Marital_Status`.
  Note the mixed-type issue; expose a FAMD-vs-scaled-PCA switch in config and
  justify the chosen path in the writeup.
- **Critical:** drop `AcceptedCmp*`, `Response`, `Complain` before returning the
  feature matrix. Keep them in a separate held-out frame keyed by `ID`.

### 3. Clustering (`src/clustering.py`)
- **Cluster tendency** first (Hopkins statistic). If tendency is weak, say so —
  don't proceed as if structure is guaranteed.
- **Multicollinearity check** on the non-PCA path: report the feature correlation
  matrix / VIF. Correlated features inflate their shared direction in Euclidean
  distance; note it and let it inform the PCA decision.
- **k-selection battery**: elbow (inertia), silhouette, gap statistic,
  Davies-Bouldin. Save all curves. Reconcile disagreement explicitly and record
  the decision + reasoning. (No gap-stat in sklearn — use a library or implement.)
- **PCA decision**: run clustering with and without PCA (variance target from
  config, e.g. 0.90). Compare silhouette and stability. Keep whichever wins;
  report the comparison. State the caveat that PCA maximizes variance, not
  cluster separability.
- **Fit**: KMeans (`n_init` high) as primary; Agglomerative (and optionally GMM)
  as cross-checks. Report agreement between methods (adjusted Rand index).
- **Stability**: bootstrap resampling with Jaccard similarity per cluster
  (config: `n_bootstrap`). Flag clusters below `stability_threshold` as fragile
  (convention: >=0.75 stable, 0.6-0.75 doubtful, <0.6 dissolved).

### 4. Validation — the centerpiece (`src/validation.py`)
- Re-join the held-out response frame by `ID`.
- Test whether clusters differ in campaign acceptance:
  - Per-cluster acceptance rate for each campaign and overall `Response`.
  - Chi-square test of independence (cluster x responded). **Check the expected-count
    >=5 assumption; fall back to Fisher's exact where cells are sparse.** Report the
    statistic, p-value, and effect size (Cramer's V).
  - Apply a **multiple-testing correction** (Holm/Bonferroni) across the five
    campaigns + overall response.
  - Rate lift vs base rate per segment.
- Write the verdict plainly, including a null result if that's what happens.

**Null-result fallback:** if segments do not separate on response, do not force it.
Report the null honestly, then pivot the deliverable to the segmentation's
descriptive value (who the customers are, spend/channel structure) and state clearly
that it is not a validated targeting tool. This is a legitimate, defensible outcome.

### 5. Profiling & strategy inputs (`src/profiling.py`)
- Profile clusters on **original, un-transformed** features for readability.
- Attach a rough per-segment value estimate (monetary x a retention proxy such as
  inverse recency) — clearly labeled as a heuristic, not a modeled CLV.
- Produce per-segment strategy inputs anchored to the *measured* response behavior
  from stage 4, not narrative invention.

### 6. Reporting (`src/viz.py`, `main.py`)
- Save all figures to `reports/figures/`.
- `main.py` writes `reports/findings.md`: audit summary, k decision, PCA decision,
  stability results, the response-validation verdict, and segment strategies.

## Config (`config/config.yaml`) — must include
`random_state`, `k_range`, `pca_variance_target`, `use_pca` (auto/true/false),
`n_bootstrap`, `stability_threshold`, `alpha`, `income_outlier_cap`,
`max_plausible_age`, `scaler` (robust/standard), `log_monetary` (bool),
feature-encoding choice (`famd` | `scaled_pca`).

## Coding conventions
- Python 3.11+, `src/` importable package, functions pure where practical.
- Structured logging (not prints) for audit and decisions; log to stdout.
- Type hints on public functions; docstrings state the *why*, not just the *what*.
- Unit tests for feature engineering + cleaning edge cases (incl. engagement
  zero-division and marital mapping).
- No hard-coded paths or seeds outside config.
- Optional `Makefile`: `make setup`, `make run`, `make test`.

## Deliverables
- Runnable pipeline (`python main.py`) producing figures + `findings.md`.
- README with the story, the response-validation result, honest limitations, a
  **data-acquisition note** (data is not committed; link to the Kaggle source and
  where to place `marketing_campaign.csv`), and the responsible-use note.
- Build progress tracked via the **Build checklist** section at the end of this file.
- (Optional) consulting-style writeup mirroring the churn/liquor project format.
- Run the `repo-ready` pass before any public push.

## Explicit limitations to state
Single-firm, cross-sectional snapshot; association not causation; small n;
retrospective response validation (not a controlled test); segments are a
descriptive tool, not a targeting guarantee.

## Build checklist
Tick each item as its stage passes review. The response-hold-out gate in Stage 2
is the one the "predicts response" claim rests on — do not proceed past it unchecked.

**Setup**
- [x] Environment + pinned requirements.txt installed
- [x] config.yaml reviewed and values confirmed
- [x] .gitignore excludes raw data; `python main.py` runs clean end to end

**Data (Stage 1)**
- [x] Tab-separated load verified (shape ~2,240 x ~29)
- [x] Constant columns Z_CostContact, Z_Revenue dropped
- [x] Income missing values handled (count reported) + outlier rule applied
- [x] Impossible ages removed with stated cutoff
- [x] Marital_Status junk categories mapped (documented mapping)
- [x] Dt_Customer parsed to date; audit summary table produced

**Features (Stage 2)**
- [x] RFM (recency given; frequency, monetary), tenure, household, channel mix, engagement
- [x] Engagement ratio guards against zero web purchases (covered in tests)
- [x] log1p on monetary + scaling applied (robust/standard as configured)
- [x] Education ordinal + marital nominal encoding; mixed-type caveat noted
- [x] Response columns dropped into held-out frame keyed by ID  <- integrity gate

**Clustering (Stage 3)**
- [x] Hopkins tendency reported (flagged honestly if weak)
- [x] Multicollinearity / VIF check on non-PCA path
- [x] k-battery run (elbow, silhouette, gap, Davies-Bouldin); disagreement reconciled in writing
- [x] PCA vs no-PCA compared; winner chosen on evidence; variance caveat stated
- [x] KMeans + Agglomerative (+/- GMM) cross-check with agreement metric (ARI)
- [x] Bootstrap Jaccard stability; fragile clusters flagged

**Validation — the centerpiece (Stage 4)**
- [x] Per-segment acceptance rates + overall response
- [x] Chi-square with expected-count check; Fisher's exact fallback where sparse
- [x] Multiple-testing correction applied across campaigns + response
- [x] Cramer's V effect size + rate lift vs base rate per segment
- [x] Verdict written plainly (including null result if that's the truth)

**Profiling & reporting (Stage 5)**
- [x] Profiles on original (un-transformed) features
- [x] Heuristic per-segment value estimate (clearly labeled, not modeled CLV)
- [x] Strategy inputs anchored to measured response, not narrative invention
- [x] reports/findings.md + README (story, validation result, limitations, data-acquisition note, responsible-use note)

**Pre-share pass**
- [x] Unit tests for feature engineering + cleaning pass
- [ ] repo-ready pass run before pushing public
