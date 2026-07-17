"""Tests for src/validation.py: re-join, response rates, association tests, verdict."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import ValidationConfig
from src.validation import (
    RESPONSE_COLS,
    _effect_size_label,
    association_test,
    rejoin,
    run_validation,
    segment_response_rates,
)

RANDOM_STATE = 42
CONFIG = ValidationConfig(alpha=0.05, multiple_testing="holm", min_expected_count=5)


def _holdout_df(n_per_cluster: int = 100) -> tuple[pd.Series, pd.DataFrame]:
    """2 clusters of n_per_cluster rows each, indexed by ID starting at 1."""
    n = n_per_cluster * 2
    ids = pd.RangeIndex(1, n + 1, name="ID")
    labels = pd.Series(
        [0] * n_per_cluster + [1] * n_per_cluster, index=ids, name="cluster"
    )
    holdout_df = pd.DataFrame(0, index=ids, columns=RESPONSE_COLS)
    return labels, holdout_df


def test_rejoin_adds_cluster_column_aligned_by_id() -> None:
    labels, holdout_df = _holdout_df(n_per_cluster=5)
    joined = rejoin(labels, holdout_df)
    assert list(joined["cluster"]) == list(labels)
    assert joined.index.equals(holdout_df.index)


def test_rejoin_raises_on_mismatched_index() -> None:
    labels, holdout_df = _holdout_df(n_per_cluster=5)
    mismatched = holdout_df.set_axis(holdout_df.index + 1000)
    with pytest.raises(ValueError, match="same ID index"):
        rejoin(labels, mismatched)


def test_segment_response_rates_computes_base_rate_and_lift() -> None:
    labels, holdout_df = _holdout_df(n_per_cluster=10)
    # cluster 0 always accepts AcceptedCmp1, cluster 1 never does
    holdout_df.loc[labels[labels == 0].index, "AcceptedCmp1"] = 1
    joined = rejoin(labels, holdout_df)
    rates = segment_response_rates(joined, ["AcceptedCmp1"])

    cluster0 = rates[
        (rates["campaign"] == "AcceptedCmp1") & (rates["cluster"] == 0)
    ].iloc[0]
    cluster1 = rates[
        (rates["campaign"] == "AcceptedCmp1") & (rates["cluster"] == 1)
    ].iloc[0]
    assert cluster0["acceptance_rate"] == pytest.approx(1.0)
    assert cluster1["acceptance_rate"] == pytest.approx(0.0)
    assert cluster0["base_rate"] == pytest.approx(0.5)
    assert cluster0["lift"] == pytest.approx(2.0)
    assert cluster1["lift"] == pytest.approx(0.0)


def test_association_uses_chi_square_when_cells_are_not_sparse() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    labels, holdout_df = _holdout_df(n_per_cluster=200)
    holdout_df["AcceptedCmp1"] = rng.integers(0, 2, size=len(holdout_df))
    joined = rejoin(labels, holdout_df)
    result = association_test(
        joined, "AcceptedCmp1", min_expected_count=5, random_state=RANDOM_STATE
    )
    assert result["method"] == "chi_square"
    assert result["min_expected_count"] >= 5


def test_association_uses_fisher_exact_for_sparse_2x2() -> None:
    ids = pd.RangeIndex(1, 11, name="ID")
    labels = pd.Series([0] * 5 + [1] * 5, index=ids, name="cluster")
    holdout_df = pd.DataFrame(0, index=ids, columns=RESPONSE_COLS)
    holdout_df.loc[ids[:1], "AcceptedCmp1"] = 1  # only 1 acceptance total -> sparse
    joined = rejoin(labels, holdout_df)
    result = association_test(
        joined, "AcceptedCmp1", min_expected_count=5, random_state=RANDOM_STATE
    )
    assert result["method"] == "fisher_exact"
    assert 0 <= result["p_value"] <= 1


def test_association_uses_permutation_for_sparse_larger_table() -> None:
    ids = pd.RangeIndex(1, 31, name="ID")
    labels = pd.Series([0] * 10 + [1] * 10 + [2] * 10, index=ids, name="cluster")
    holdout_df = pd.DataFrame(0, index=ids, columns=RESPONSE_COLS)
    holdout_df.loc[ids[:2], "AcceptedCmp1"] = 1  # sparse, 3 clusters -> not 2x2
    joined = rejoin(labels, holdout_df)
    result = association_test(
        joined, "AcceptedCmp1", min_expected_count=5, random_state=RANDOM_STATE
    )
    assert result["method"] == "permutation"
    assert 0 <= result["p_value"] <= 1


def test_association_detects_strong_signal_with_low_pvalue() -> None:
    labels, holdout_df = _holdout_df(n_per_cluster=100)
    holdout_df.loc[labels[labels == 0].index, "AcceptedCmp1"] = 1  # perfect separation
    joined = rejoin(labels, holdout_df)
    result = association_test(
        joined, "AcceptedCmp1", min_expected_count=5, random_state=RANDOM_STATE
    )
    assert result["p_value"] < 0.001
    assert result["cramers_v"] > 0.9


def test_effect_size_label_thresholds() -> None:
    assert _effect_size_label(0.05) == "negligible"
    assert _effect_size_label(0.2) == "small"
    assert _effect_size_label(0.4) == "medium"
    assert _effect_size_label(0.6) == "large"


def test_run_validation_null_result_when_no_association() -> None:
    # Identical response proportions in both clusters -> chi2 exactly 0
    # (observed == expected under independence), a deterministic null.
    labels, holdout_df = _holdout_df(n_per_cluster=100)
    for col in RESPONSE_COLS:
        for cluster_labels in (labels[labels == 0], labels[labels == 1]):
            accept_idx = cluster_labels.index[
                :20
            ]  # exactly 20% acceptance in both clusters
            holdout_df.loc[accept_idx, col] = 1

    result = run_validation(labels, holdout_df, CONFIG, RANDOM_STATE)
    assert result.tests["significant"].sum() == 0
    assert "NULL RESULT" in result.verdict


def test_run_validation_significant_result_when_strong_association() -> None:
    labels, holdout_df = _holdout_df(n_per_cluster=150)
    # AcceptedCmp1: cluster 0 always accepts, cluster 1 never does.
    holdout_df.loc[labels[labels == 0].index, "AcceptedCmp1"] = 1
    # All other columns: identical (null) proportions in both clusters.
    for col in RESPONSE_COLS:
        if col == "AcceptedCmp1":
            continue
        for cluster_labels in (labels[labels == 0], labels[labels == 1]):
            accept_idx = cluster_labels.index[:30]
            holdout_df.loc[accept_idx, col] = 1

    result = run_validation(labels, holdout_df, CONFIG, RANDOM_STATE)
    assert result.tests["significant"].sum() == 1
    assert result.tests.loc[
        result.tests["campaign"] == "AcceptedCmp1", "significant"
    ].iloc[0]
    assert "AcceptedCmp1" in result.verdict
    assert "NULL RESULT" not in result.verdict
