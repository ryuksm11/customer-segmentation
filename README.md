# Customer segmentation that predicts campaign response

A customer segmentation for a retail firm, validated against real marketing-campaign
response rather than just described. The central claim this project tests:

> Segments discovered from demographics and purchasing behavior alone — with all
> campaign-response information held out — differ significantly in how customers
> actually responded to past campaigns, and can therefore guide where the next
> marketing dollar goes.

## The result, honestly

Two segments were found (k=2). The cluster structure itself is **fragile**: silhouette
is weak (0.21) and bootstrap resampling flags both clusters as "dissolved" (mean
Jaccard 0.56–0.60, below the 0.75 "stable" convention) — this segmentation is not a
crisp, textbook partition.

Despite that fragility, the response-validation test (the project's centerpiece) found
a **real, statistically significant association**: after re-joining the held-out
campaign-response data and applying a Holm correction across 6 tests (5 campaigns +
overall `Response`), **5 of 6 remain significant**. One cluster (n=1517, "high
engagement": higher income, spend, and purchase frequency) consistently out-responds
the other (n=719) across `AcceptedCmp1`, `AcceptedCmp2`, `AcceptedCmp4`, `AcceptedCmp5`,
and overall `Response`, with lift ranging 1.19x–1.47x. `AcceptedCmp3` shows no
detectable difference.

**The honest caveat:** effect sizes are uniformly small (Cramér's V 0.08–0.20). With
n=2236, small effects reach very low p-values — statistically significant is not the
same as practically large. Read this as "a real but modest signal," not "strong
predictive power." Full methodology, every diagnostic, and the complete verdict are in
[`reports/findings.md`](reports/findings.md); supporting figures are in
[`reports/figures/`](reports/figures/).

## Data acquisition

The raw data is **not committed** to this repository (see `.gitignore`). It is the
"Customer Personality Analysis" dataset (tab-separated, ~2,240 rows, ~29 columns),
provided by Dr. Omar Romero-Hernandez.

Kaggle listing: <https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis>

Download `marketing_campaign.csv` and place it at:

```
data/raw/marketing_campaign.csv
```

## Setup

Requires Python 3.11 (see `.python-version` — the pinned `numpy==1.26.4` does not
support 3.13).

```bash
conda create -n cseg python=3.11
conda activate cseg
pip install -r requirements.txt
```

## Running

```bash
python main.py
```

This runs the full pipeline (load → audit/clean → engineer features → cluster →
validate → profile → report) and writes:

- `reports/findings.md` — the full write-up: audit summary, k-selection and PCA
  decisions, stability results, the response-validation verdict, segment profiles,
  and strategy inputs.
- `reports/figures/*.png` — every diagnostic and report figure.

## Testing

```bash
python -m pytest tests/
ruff check .
ruff format --check .
```

## Project structure

```
config/config.yaml   # every seed, threshold, and path — nothing hard-coded in src/
src/config.py         # load + validate config.yaml
src/data.py           # load_raw, audit, clean
src/features.py        # engineer + scale + encode; drops response columns here
src/clustering.py     # tendency, k-selection, PCA decision, fit, stability
src/validation.py     # re-joins response, tests association
src/profiling.py      # segment profiles, value heuristic, strategy inputs
src/viz.py            # report figures -> reports/figures/
main.py               # orchestrates end to end, writes reports/findings.md
scripts/               # supplementary, non-pipeline entry points (see below)
tests/                # unit tests for every module above
```

### Supplementary: k-sensitivity check

`python scripts/k_sensitivity_check.py` fits the k-selection battery's runner-up k (the
elbow method's disagreeing vote) on the identical feature space and runs it through the
same validation as the chosen k, as a robustness check — not a re-decision of k (see the
script's docstring for why). Writes `reports/k_sensitivity_check.md`.

## Methodology summary

1. **Load & audit** ([`src/data.py`](src/data.py)): tab-separated load; drop constant
   columns; impute/cap Income issues; remove implausible ages; consolidate junk
   `Marital_Status` categories — every issue logged with the count affected and the fix
   applied.
2. **Feature engineering** ([`src/features.py`](src/features.py)): RFM, tenure,
   household composition, channel mix, engagement ratio (with an explicit zero-division
   guard), log1p + `RobustScaler` on monetary features. Campaign-response columns are
   physically moved into a separate frame here — the integrity gate the "predicts
   response" claim rests on.
3. **Clustering** ([`src/clustering.py`](src/clustering.py)): Hopkins tendency,
   multicollinearity/VIF check, a k-selection battery (elbow, silhouette, gap statistic,
   Davies-Bouldin — reconciled explicitly when they disagree), a PCA-vs-no-PCA
   comparison, KMeans as primary with Agglomerative cross-checked via adjusted Rand
   index, and bootstrap Jaccard stability.
4. **Validation** ([`src/validation.py`](src/validation.py)) — the centerpiece:
   re-joins the held-out response data; chi-square test per campaign with an
   expected-count check (Fisher's exact / permutation fallback where sparse); Holm
   correction across all 6 tests; Cramér's V effect size and rate lift per segment.
5. **Profiling & reporting** ([`src/profiling.py`](src/profiling.py),
   [`src/viz.py`](src/viz.py), [`main.py`](main.py)): segment profiles on original
   (un-transformed) features, a heuristic per-segment value estimate (spend × an
   inverse-recency proxy — explicitly not a modeled CLV), and strategy inputs anchored
   to the campaigns Stage 4 actually found significant.

## Limitations

- Single-firm, cross-sectional snapshot; findings may not generalize to other firms or
  time periods.
- Association, not causation: campaigns were not randomly assigned, so response
  differences may reflect confounds rather than a causal effect of segment membership.
- Small n relative to the number of tests and features; effect sizes are small even
  where statistically significant.
- Retrospective response validation, not a controlled experiment.
- The cluster structure itself is fragile under bootstrap resampling (see
  `reports/findings.md` §2) — treat segment boundaries as approximate, not exact.
- Segments are a descriptive/targeting-input tool, not a guarantee of campaign
  performance.

## Responsible use

This segmentation uses demographic attributes — marital status, presence of children,
education, income — as inputs for marketing targeting. These are sensitive attributes:
targeting decisions built on them should avoid stereotyping language, avoid using
segment membership as a proxy for protected characteristics, and should be reviewed
against applicable fair-marketing guidance before any operational use. The clusters are
statistical groupings observed in one retailer's historical data, not causal or
predictive profiles of any individual customer.

## License

[MIT](LICENSE)
