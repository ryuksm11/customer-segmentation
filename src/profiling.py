"""Profile clusters on original features, estimate segment value, and derive strategy inputs.

`profile_clusters()`/`profile_categorical()` operate on `features.engineer_features()`'s
output directly -- original units (dollars, days), not the log1p/scaled/encoded
matrix clustering used -- so profiles are human-readable. `estimate_segment_value()`
is an explicit heuristic (spend x inverse-recency), not a modeled CLV.
`build_strategy_inputs()` only surfaces campaigns Stage 4 found statistically
significant, with a mechanical lift-threshold recommendation -- no invented
uplift/ROI figures.
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

CATEGORICAL_PROFILE_COLS = ["Education", "Marital_Status"]

# Lift thresholds for the mechanical strategy recommendation -- symmetric
# +/-10% around the base rate, applied only to campaigns Stage 4 already
# found statistically significant (see build_strategy_inputs()).
LIFT_PRIORITIZE_THRESHOLD = 1.1
LIFT_DEPRIORITIZE_THRESHOLD = 0.9


def profile_clusters(engineered_df: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Per-cluster mean of every numeric feature, in original units.

    Args:
        engineered_df: Output of `features.engineer_features()` (original
            units -- not the scaled/encoded matrix used for clustering).
        labels: Cluster assignments, indexed by ID (same index as engineered_df).

    Returns:
        DataFrame indexed by cluster, with an "n" column plus the mean of
        every numeric feature.
    """
    df = engineered_df.assign(cluster=labels)
    numeric_cols = df.select_dtypes(include="number").columns.drop("cluster")
    profile = df.groupby("cluster")[numeric_cols].mean()
    profile.insert(0, "n", df.groupby("cluster").size())
    logger.info(
        "Profiled %d cluster(s) on %d numeric feature(s).",
        len(profile),
        len(numeric_cols),
    )
    return profile


def profile_categorical(
    engineered_df: pd.DataFrame,
    labels: pd.Series,
    columns: list[str] = CATEGORICAL_PROFILE_COLS,
) -> dict[str, pd.DataFrame]:
    """Per-cluster category proportions for each categorical column.

    Args:
        engineered_df: Output of `features.engineer_features()`.
        labels: Cluster assignments, indexed by ID.
        columns: Categorical columns to profile.

    Returns:
        Dict of column name -> DataFrame of proportions (cluster x category).
    """
    df = engineered_df.assign(cluster=labels)
    return {
        col: pd.crosstab(df["cluster"], df[col], normalize="index") for col in columns
    }


def estimate_segment_value(
    engineered_df: pd.DataFrame, labels: pd.Series
) -> pd.DataFrame:
    """Heuristic per-segment value: mean spend x an inverse-recency retention proxy.

    This is explicitly a heuristic ranking tool, NOT a modeled customer
    lifetime value -- it combines observed Monetary spend with 1/(Recency+1)
    (higher for customers who purchased more recently) so segments can be
    roughly ordered by "how much do they spend, and are they still active."

    Args:
        engineered_df: Output of `features.engineer_features()`.
        labels: Cluster assignments, indexed by ID.

    Returns:
        DataFrame indexed by cluster with mean_monetary, mean_retention_proxy,
        and heuristic_value_score (their product).
    """
    retention_proxy = 1 / (engineered_df["Recency"] + 1)
    df = engineered_df.assign(cluster=labels, retention_proxy=retention_proxy)
    value = df.groupby("cluster").agg(
        mean_monetary=("Monetary", "mean"),
        mean_retention_proxy=("retention_proxy", "mean"),
    )
    value["heuristic_value_score"] = (
        value["mean_monetary"] * value["mean_retention_proxy"]
    )
    logger.info(
        "Segment value estimate (heuristic, not modeled CLV):\n%s", value.to_string()
    )
    return value


def _lift_recommendation(lift: float) -> str:
    """Mechanical, threshold-based recommendation label from a measured lift value."""
    if pd.isna(lift):
        return "no data"
    if lift >= LIFT_PRIORITIZE_THRESHOLD:
        return "prioritize"
    if lift <= LIFT_DEPRIORITIZE_THRESHOLD:
        return "deprioritize"
    return "no strong signal"


def build_strategy_inputs(rates: pd.DataFrame, tests: pd.DataFrame) -> pd.DataFrame:
    """Per-(cluster, campaign) strategy recommendation, restricted to significant campaigns.

    Anchored entirely to Stage 4's measured results: only campaigns that
    remained significant after multiple-testing correction are included,
    and the recommendation is a mechanical threshold on the measured lift
    -- no invented uplift or ROI figures.

    Args:
        rates: `validation.segment_response_rates()` output.
        tests: `validation.ValidationResult.tests` (must have a
            "significant" column from `run_validation()`).

    Returns:
        DataFrame filtered to significant campaigns, with a "recommendation"
        column, sorted by campaign then cluster. Empty if no campaign was
        significant (the null-result case).
    """
    significant_campaigns = set(tests.loc[tests["significant"], "campaign"])
    subset = rates[rates["campaign"].isin(significant_campaigns)].copy()
    subset["recommendation"] = subset["lift"].apply(_lift_recommendation)
    subset = subset.sort_values(["campaign", "cluster"]).reset_index(drop=True)
    logger.info(
        "Strategy inputs: %d significant campaign(s) of %d tested.",
        len(significant_campaigns),
        len(tests),
    )
    return subset
