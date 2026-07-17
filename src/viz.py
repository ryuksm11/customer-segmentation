"""Render and save all report/profile figures to reports/figures/.

Stage 3's diagnostic figures (k-selection battery, PCA variance, cluster
stability) are saved by src/clustering.py itself, since they're tightly
coupled to those computations. This module owns everything downstream:
cluster profiles, campaign response rates, segment value, and a 2D
cluster-separation scatter for visual intuition.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

PROFILE_HIGHLIGHT_COLS = ["Income", "Monetary", "Frequency", "Recency", "Tenure", "Age"]


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path


def plot_cluster_profile(
    profile: pd.DataFrame,
    figures_dir: Path,
    columns: list[str] = PROFILE_HIGHLIGHT_COLS,
) -> Path:
    """Save a small-multiples panel comparing selected original-unit features across clusters."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, col in zip(axes.flat, columns, strict=True):
        ax.bar(profile.index.astype(str), profile[col])
        ax.set_title(col)
        ax.set_xlabel("cluster")
    fig.suptitle("Cluster profile (original units, mean per cluster)")
    return _save_fig(fig, figures_dir / "cluster_profile.png")


def plot_response_rates(
    rates: pd.DataFrame, tests: pd.DataFrame, figures_dir: Path
) -> Path:
    """Save a grouped bar chart of campaign acceptance rate by cluster.

    Base rate is marked per campaign; significant campaigns (after
    multiple-testing correction) are flagged with an asterisk.
    """
    campaigns = tests["campaign"].tolist()
    clusters = sorted(rates["cluster"].unique())
    x = np.arange(len(campaigns))
    width = 0.8 / len(clusters)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, cluster in enumerate(clusters):
        cluster_rates = (
            rates[rates["cluster"] == cluster]
            .set_index("campaign")
            .loc[campaigns, "acceptance_rate"]
        )
        ax.bar(x + i * width, cluster_rates.values, width, label=f"cluster {cluster}")

    group_center = x + width * (len(clusters) - 1) / 2
    base_rates = (
        rates.drop_duplicates("campaign")
        .set_index("campaign")
        .loc[campaigns, "base_rate"]
    )
    ax.scatter(
        group_center,
        base_rates.values,
        color="black",
        marker="_",
        s=300,
        label="base rate",
    )

    significant = tests.set_index("campaign").loc[campaigns, "significant"]
    y_top = ax.get_ylim()[1]
    for xi, is_significant in zip(group_center, significant, strict=True):
        if is_significant:
            ax.text(xi, y_top * 0.97, "*", ha="center", fontsize=16)

    ax.set_xticks(group_center)
    ax.set_xticklabels(campaigns, rotation=30, ha="right")
    ax.set_ylabel("Acceptance rate")
    ax.set_title(
        "Campaign acceptance rate by cluster (* = significant after correction)"
    )
    ax.legend()
    return _save_fig(fig, figures_dir / "response_rates.png")


def plot_segment_value(value_df: pd.DataFrame, figures_dir: Path) -> Path:
    """Save a bar chart of the heuristic per-segment value score."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(value_df.index.astype(str), value_df["heuristic_value_score"])
    ax.set_xlabel("cluster")
    ax.set_ylabel("Heuristic value score (mean spend x inverse-recency proxy)")
    ax.set_title("Per-segment value estimate (heuristic, not modeled CLV)")
    return _save_fig(fig, figures_dir / "segment_value.png")


def plot_cluster_scatter(
    X: pd.DataFrame, labels: pd.Series, random_state: int, figures_dir: Path
) -> Path:
    """Save a 2D scatter of clusters for visual intuition.

    Reuses X's own PC1/PC2 if the winning clustering path was already PCA;
    otherwise fits a fresh 2-component PCA purely for this plot. Caveat: 2
    components rarely capture full separability -- this illustrates the
    clustering, it isn't proof of separation (see the silhouette/stability
    diagnostics from Stage 3 for that).
    """
    if {"PC1", "PC2"}.issubset(X.columns):
        coords = X[["PC1", "PC2"]]
    else:
        pca = PCA(n_components=2, random_state=random_state)
        coords = pd.DataFrame(
            pca.fit_transform(X.values), index=X.index, columns=["PC1", "PC2"]
        )

    fig, ax = plt.subplots(figsize=(7, 6))
    for cluster in sorted(labels.unique()):
        mask = labels == cluster
        ax.scatter(
            coords.loc[mask, "PC1"],
            coords.loc[mask, "PC2"],
            label=f"cluster {cluster}",
            alpha=0.5,
            s=15,
        )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Cluster separation (first 2 components -- illustrative only)")
    ax.legend()
    return _save_fig(fig, figures_dir / "cluster_scatter.png")


def save_all_report_figures(
    profile: pd.DataFrame,
    value_df: pd.DataFrame,
    rates: pd.DataFrame,
    tests: pd.DataFrame,
    X: pd.DataFrame,
    labels: pd.Series,
    random_state: int,
    figures_dir: Path,
) -> list[Path]:
    """Render and save every Stage 5 report figure. Returns the saved paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_cluster_profile(profile, figures_dir),
        plot_response_rates(rates, tests, figures_dir),
        plot_segment_value(value_df, figures_dir),
        plot_cluster_scatter(X, labels, random_state, figures_dir),
    ]
