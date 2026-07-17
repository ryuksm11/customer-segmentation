"""Tests for src/profiling.py: cluster profiles, segment value heuristic, strategy inputs."""

from __future__ import annotations

import pandas as pd
import pytest

from src.profiling import (
    _lift_recommendation,
    build_strategy_inputs,
    estimate_segment_value,
    profile_categorical,
    profile_clusters,
)


def _engineered_df() -> tuple[pd.DataFrame, pd.Series]:
    ids = pd.RangeIndex(1, 7, name="ID")
    df = pd.DataFrame(
        {
            "Income": [50000, 60000, 70000, 10000, 20000, 30000],
            "Monetary": [1000, 1200, 800, 100, 200, 150],
            "Recency": [9, 9, 9, 99, 99, 99],
            "Education": ["Graduation", "Graduation", "PhD", "Basic", "Basic", "Basic"],
            "Marital_Status": [
                "Married",
                "Married",
                "Single",
                "Single",
                "Single",
                "Divorced",
            ],
        },
        index=ids,
    )
    labels = pd.Series([0, 0, 0, 1, 1, 1], index=ids, name="cluster")
    return df, labels


def test_profile_clusters_computes_mean_per_cluster_and_n() -> None:
    df, labels = _engineered_df()
    profile = profile_clusters(df, labels)
    assert list(profile["n"]) == [3, 3]
    assert profile.loc[0, "Income"] == pytest.approx((50000 + 60000 + 70000) / 3)
    assert profile.loc[1, "Income"] == pytest.approx((10000 + 20000 + 30000) / 3)


def test_profile_categorical_computes_proportions_summing_to_one() -> None:
    df, labels = _engineered_df()
    profiles = profile_categorical(df, labels, columns=["Education", "Marital_Status"])
    assert set(profiles) == {"Education", "Marital_Status"}
    for table in profiles.values():
        assert table.sum(axis=1).round(6).eq(1.0).all()
    assert profiles["Education"].loc[0, "Graduation"] == pytest.approx(2 / 3)
    assert profiles["Marital_Status"].loc[1, "Single"] == pytest.approx(2 / 3)


def test_estimate_segment_value_matches_manual_formula() -> None:
    df, labels = _engineered_df()
    value = estimate_segment_value(df, labels)
    expected_mean_monetary_0 = (1000 + 1200 + 800) / 3
    expected_mean_retention_0 = (1 / 10 + 1 / 10 + 1 / 10) / 3
    assert value.loc[0, "mean_monetary"] == pytest.approx(expected_mean_monetary_0)
    assert value.loc[0, "mean_retention_proxy"] == pytest.approx(
        expected_mean_retention_0
    )
    assert value.loc[0, "heuristic_value_score"] == pytest.approx(
        expected_mean_monetary_0 * expected_mean_retention_0
    )


def test_estimate_segment_value_higher_for_bigger_spender_more_recent() -> None:
    df, labels = _engineered_df()
    value = estimate_segment_value(df, labels)
    # cluster 0: higher spend AND more recent (lower Recency) than cluster 1
    assert value.loc[0, "heuristic_value_score"] > value.loc[1, "heuristic_value_score"]


def test_lift_recommendation_thresholds() -> None:
    assert _lift_recommendation(1.5) == "prioritize"
    assert _lift_recommendation(1.1) == "prioritize"
    assert _lift_recommendation(1.0) == "no strong signal"
    assert _lift_recommendation(0.9) == "deprioritize"
    assert _lift_recommendation(0.5) == "deprioritize"
    assert _lift_recommendation(float("nan")) == "no data"


def test_build_strategy_inputs_filters_to_significant_campaigns_only() -> None:
    rates = pd.DataFrame(
        {
            "campaign": ["A", "A", "B", "B"],
            "cluster": [0, 1, 0, 1],
            "n": [10, 10, 10, 10],
            "acceptance_rate": [0.3, 0.1, 0.2, 0.2],
            "base_rate": [0.2, 0.2, 0.2, 0.2],
            "lift": [1.5, 0.5, 1.0, 1.0],
        }
    )
    tests = pd.DataFrame({"campaign": ["A", "B"], "significant": [True, False]})
    strategy = build_strategy_inputs(rates, tests)
    assert set(strategy["campaign"]) == {"A"}
    assert list(strategy.sort_values("cluster")["recommendation"]) == [
        "prioritize",
        "deprioritize",
    ]


def test_build_strategy_inputs_empty_for_null_result() -> None:
    rates = pd.DataFrame(
        {
            "campaign": ["A", "A"],
            "cluster": [0, 1],
            "n": [10, 10],
            "acceptance_rate": [0.2, 0.2],
            "base_rate": [0.2, 0.2],
            "lift": [1.0, 1.0],
        }
    )
    tests = pd.DataFrame({"campaign": ["A"], "significant": [False]})
    strategy = build_strategy_inputs(rates, tests)
    assert strategy.empty
