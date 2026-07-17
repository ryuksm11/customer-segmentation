"""Tests for src/viz.py: report figures render and save without error."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.viz import (
    plot_cluster_profile,
    plot_cluster_scatter,
    plot_response_rates,
    plot_segment_value,
    save_all_report_figures,
)

RANDOM_STATE = 42


def _profile_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "n": [10, 8],
            "Income": [50000, 30000],
            "Monetary": [800, 200],
            "Frequency": [12, 4],
            "Recency": [10, 60],
            "Tenure": [400, 200],
            "Age": [45, 35],
        },
        index=pd.Index([0, 1], name="cluster"),
    )


def _rates_and_tests() -> tuple[pd.DataFrame, pd.DataFrame]:
    campaigns = ["AcceptedCmp1", "Response"]
    rates = pd.DataFrame(
        {
            "campaign": campaigns * 2,
            "cluster": [0, 0, 1, 1],
            "n": [10, 10, 8, 8],
            "acceptance_rate": [0.3, 0.2, 0.05, 0.15],
            "base_rate": [0.2, 0.18, 0.2, 0.18],
            "lift": [1.5, 1.1, 0.25, 0.83],
        }
    )
    tests = pd.DataFrame({"campaign": campaigns, "significant": [True, False]})
    return rates, tests


def test_plot_cluster_profile_saves_file(tmp_path: Path) -> None:
    path = plot_cluster_profile(_profile_df(), tmp_path)
    assert path.exists()
    assert path.stat().st_size > 0


def test_plot_response_rates_saves_file(tmp_path: Path) -> None:
    rates, tests = _rates_and_tests()
    path = plot_response_rates(rates, tests, tmp_path)
    assert path.exists()


def test_plot_segment_value_saves_file(tmp_path: Path) -> None:
    value_df = pd.DataFrame(
        {"heuristic_value_score": [120.0, 15.0]}, index=pd.Index([0, 1], name="cluster")
    )
    path = plot_segment_value(value_df, tmp_path)
    assert path.exists()


def test_plot_cluster_scatter_computes_fresh_pca_when_no_pc_columns(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    ids = pd.RangeIndex(1, 41, name="ID")
    X = pd.DataFrame(
        rng.normal(size=(40, 5)), index=ids, columns=[f"f{i}" for i in range(5)]
    )
    labels = pd.Series([0] * 20 + [1] * 20, index=ids, name="cluster")
    path = plot_cluster_scatter(X, labels, RANDOM_STATE, tmp_path)
    assert path.exists()


def test_plot_cluster_scatter_reuses_existing_pc_columns(tmp_path: Path) -> None:
    ids = pd.RangeIndex(1, 21, name="ID")
    X = pd.DataFrame(
        {"PC1": range(20), "PC2": range(20, 40), "PC3": range(40, 60)}, index=ids
    )
    labels = pd.Series([0] * 10 + [1] * 10, index=ids, name="cluster")
    path = plot_cluster_scatter(X, labels, RANDOM_STATE, tmp_path)
    assert path.exists()


def test_save_all_report_figures_produces_four_files(tmp_path: Path) -> None:
    profile = _profile_df()
    value_df = pd.DataFrame(
        {"heuristic_value_score": [120.0, 15.0]}, index=pd.Index([0, 1], name="cluster")
    )
    rates, tests = _rates_and_tests()
    ids = pd.RangeIndex(1, 19, name="ID")
    X = pd.DataFrame({"PC1": range(18), "PC2": range(18, 36)}, index=ids)
    labels = pd.Series([0] * 10 + [1] * 8, index=ids, name="cluster")

    figures_dir = tmp_path / "figures"
    paths = save_all_report_figures(
        profile, value_df, rates, tests, X, labels, RANDOM_STATE, figures_dir
    )

    assert len(paths) == 4
    assert all(p.exists() for p in paths)
