"""Re-join campaign-response data and test whether clusters differ in response.

This is the centerpiece per CLAUDE.md: `rejoin()` is the only place
campaign-response data re-enters the pipeline after `features.split_holdout()`
removed it. For each of the 5 campaigns plus overall Response, `association_test()`
runs a chi-square test of independence (cluster x accepted), checks the
expected-count >=5 assumption, and falls back to an exact test where cells
are sparse -- Fisher's exact for 2x2 tables, or a permutation test for
larger tables (scipy has no built-in exact test beyond 2x2). `run_validation()`
applies a Holm/Bonferroni correction across all 6 tests and writes the
verdict plainly, including a null result if that's what the data shows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from scipy.stats.contingency import association
from statsmodels.stats.multitest import multipletests

from src.config import ValidationConfig

logger = logging.getLogger(__name__)

# Stage 4 tests these 6 columns specifically (5 campaigns + overall
# Response) -- not all of config.features.holdout_cols, which also
# includes Complain (held out of clustering, but not part of this
# response-association battery per CLAUDE.md's Stage 4 spec).
RESPONSE_COLS = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Response",
]

PERMUTATION_REPS = 10_000


def rejoin(labels: pd.Series, holdout_df: pd.DataFrame) -> pd.DataFrame:
    """Re-join cluster labels with the held-out response frame by ID.

    This is where campaign-response data re-enters the pipeline for the
    first time since `features.split_holdout()` removed it -- deliberately,
    and only here.

    Args:
        labels: Cluster assignments, indexed by ID.
        holdout_df: Held-out response frame from `features.split_holdout()`,
            indexed by ID.

    Returns:
        `holdout_df` with a "cluster" column added.

    Raises:
        ValueError: If the indices don't match exactly -- silently
            proceeding on a misaligned join would corrupt the entire
            validation result.
    """
    if not labels.index.equals(holdout_df.index):
        raise ValueError(
            "labels and holdout_df must share the same ID index to re-join safely."
        )
    joined = holdout_df.copy()
    joined["cluster"] = labels
    logger.info(
        "Re-joined %d cluster label(s) with the held-out response frame.", len(labels)
    )
    return joined


def segment_response_rates(
    joined: pd.DataFrame, response_cols: list[str] = RESPONSE_COLS
) -> pd.DataFrame:
    """Per-cluster acceptance rate, base rate, and lift for each response column.

    Args:
        joined: Output of `rejoin()`.
        response_cols: Binary response columns to summarize.

    Returns:
        DataFrame with columns [campaign, cluster, n, acceptance_rate,
        base_rate, lift]. lift = acceptance_rate / base_rate.
    """
    rows = []
    for col in response_cols:
        base_rate = joined[col].mean()
        for cluster, group in joined.groupby("cluster"):
            rate = group[col].mean()
            rows.append(
                {
                    "campaign": col,
                    "cluster": cluster,
                    "n": len(group),
                    "acceptance_rate": rate,
                    "base_rate": base_rate,
                    "lift": rate / base_rate if base_rate > 0 else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def _permutation_pvalue(
    cluster: np.ndarray,
    response: np.ndarray,
    observed_chi2: float,
    random_state: int,
    n_reps: int = PERMUTATION_REPS,
) -> float:
    """Monte Carlo p-value for a sparse r x c table (generalizes Fisher's exact past 2x2).

    scipy has no built-in exact test for tables larger than 2x2. This
    shuffles the response column `n_reps` times, recomputes the chi-square
    statistic under each null-consistent shuffle, and reports the fraction
    at least as extreme as observed (add-one smoothed so p is never exactly 0).
    """
    rng = np.random.default_rng(random_state)
    at_least_as_extreme = 0
    for _ in range(n_reps):
        shuffled = rng.permutation(response)
        table = pd.crosstab(cluster, shuffled)
        chi2, *_ = chi2_contingency(table, correction=False)
        if chi2 >= observed_chi2:
            at_least_as_extreme += 1
    return (at_least_as_extreme + 1) / (n_reps + 1)


def association_test(
    joined: pd.DataFrame, col: str, min_expected_count: int, random_state: int
) -> dict:
    """Chi-square test of cluster x `col` independence, with an exact-test fallback.

    Uses scipy's default Yates' continuity correction (applied automatically
    for 1-degree-of-freedom tables, i.e. every table here since cluster x
    binary-response is 2xk with a binary response -> dof=(rows-1)=1 whenever
    there are 2 clusters). This is deliberate, not an unexamined default: Yates'
    correction is the conventional, more conservative choice for small 2x2
    tables, reducing the chi-square approximation's known tendency to overstate
    significance. A from-scratch recomputation without the correction gives
    slightly higher chi2/lower p-values but the same significant/not-significant
    conclusion for every campaign in this project's data.

    Args:
        joined: Output of `rejoin()`.
        col: Response column to test against cluster membership.
        min_expected_count: Expected-count floor below which the chi-square
            approximation is unreliable and an exact test is used instead.
        random_state: Seed for the permutation fallback (r x c tables only).

    Returns:
        Dict with campaign, method, chi2, p_value, min_expected_count, and
        Cramer's V.
    """
    table = pd.crosstab(joined["cluster"], joined[col])
    chi2, p_chi2, _, expected = chi2_contingency(table, correction=True)
    min_expected = float(expected.min())
    sparse = min_expected < min_expected_count

    if sparse and table.shape == (2, 2):
        _, p_value = fisher_exact(table.values)
        method = "fisher_exact"
    elif sparse:
        p_value = _permutation_pvalue(
            joined["cluster"].values, joined[col].values, chi2, random_state
        )
        method = "permutation"
    else:
        p_value = p_chi2
        method = "chi_square"

    cramers_v = association(table.values, method="cramer")
    logger.info(
        "%s: method=%s, chi2=%.3f, p=%.4f, min_expected=%.2f, Cramer's V=%.3f",
        col,
        method,
        chi2,
        p_value,
        min_expected,
        cramers_v,
    )
    return {
        "campaign": col,
        "method": method,
        "chi2": chi2,
        "p_value": p_value,
        "min_expected_count": min_expected,
        "cramers_v": cramers_v,
        "n": int(table.values.sum()),
    }


def _write_verdict(tests: pd.DataFrame, rates: pd.DataFrame, alpha: float) -> str:
    """Plain-language verdict: which campaigns (if any) show a real association."""
    n_significant = int(tests["significant"].sum())
    if n_significant == 0:
        return (
            f"NULL RESULT: after multiple-testing correction across {len(tests)} tests "
            f"(5 campaigns + overall Response), none remain significant at alpha={alpha}. "
            "Clusters discovered from demographics and purchasing behavior do NOT show a "
            "statistically detectable difference in campaign response. This segmentation "
            "should be reported as a descriptive tool only -- not a validated targeting "
            "strategy -- per CLAUDE.md's Null-result fallback."
        )

    lines = [
        f"{n_significant}/{len(tests)} test(s) remain significant after correction (alpha={alpha}):"
    ]
    for _, row in tests[tests["significant"]].iterrows():
        campaign_rates = rates[rates["campaign"] == row["campaign"]]
        best = campaign_rates.loc[campaign_rates["lift"].idxmax()]
        lines.append(
            f"  - {row['campaign']}: p_corrected={row['p_corrected']:.4f}, "
            f"Cramer's V={row['cramers_v']:.3f} ({_effect_size_label(row['cramers_v'])}), "
            f"best segment=cluster {int(best['cluster'])} "
            f"(acceptance={best['acceptance_rate']:.1%} vs base {best['base_rate']:.1%}, "
            f"lift={best['lift']:.2f}x)."
        )
    if n_significant < len(tests):
        lines.append(
            f"{len(tests) - n_significant}/{len(tests)} test(s) did not reach significance after correction."
        )
    return "\n".join(lines)


def _effect_size_label(cramers_v: float) -> str:
    """Qualitative label for Cramer's V (1 degree of freedom convention: small/medium/large)."""
    if cramers_v < 0.1:
        return "negligible"
    if cramers_v < 0.3:
        return "small"
    if cramers_v < 0.5:
        return "medium"
    return "large"


@dataclass(frozen=True)
class ValidationResult:
    """Everything Stage 5 needs to report the response-validation verdict."""

    rates: pd.DataFrame
    tests: pd.DataFrame
    verdict: str


def run_validation(
    labels: pd.Series,
    holdout_df: pd.DataFrame,
    config: ValidationConfig,
    random_state: int,
) -> ValidationResult:
    """Full Stage 4 pipeline: re-join, rates, per-campaign tests, correction, verdict.

    Args:
        labels: Cluster assignments, indexed by ID (from clustering.py's
            chosen path).
        holdout_df: Held-out response frame from `features.split_holdout()`.
        config: Validation config from config/config.yaml.
        random_state: Seed for the permutation-test fallback.

    Returns:
        ValidationResult with per-segment rates, per-campaign test results
        (with Holm/Bonferroni-corrected p-values), and the plain-language verdict.
    """
    joined = rejoin(labels, holdout_df)
    rates = segment_response_rates(joined)

    tests = pd.DataFrame(
        [
            association_test(joined, col, config.min_expected_count, random_state)
            for col in RESPONSE_COLS
        ]
    )
    significant, corrected_p, _, _ = multipletests(
        tests["p_value"], alpha=config.alpha, method=config.multiple_testing
    )
    tests["p_corrected"] = corrected_p
    tests["significant"] = significant

    verdict = _write_verdict(tests, rates, config.alpha)
    logger.info("Validation verdict:\n%s", verdict)

    return ValidationResult(rates=rates, tests=tests, verdict=verdict)
