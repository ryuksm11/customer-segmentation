"""Tests for src/clustering.py: tendency, k-selection, PCA decision, fit, stability."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from src.clustering import (
    apply_pca,
    bootstrap_stability,
    correlation_matrix,
    cross_check_agreement,
    decide_pca,
    find_elbow,
    hopkins_statistic,
    k_selection_battery,
    reconcile_k,
    run_clustering,
    select_k_gap,
    vif_report,
)
from src.config import (
    CleaningConfig,
    ClusteringConfig,
    Config,
    FeaturesConfig,
    PathsConfig,
    SeedConfig,
    ValidationConfig,
)

RANDOM_STATE = 42


def _blobs_df(
    n_samples: int = 90, centers: int = 3, n_features: int = 4, cluster_std: float = 0.5
) -> pd.DataFrame:
    X, _ = make_blobs(
        n_samples=n_samples,
        centers=centers,
        n_features=n_features,
        cluster_std=cluster_std,
        random_state=RANDOM_STATE,
    )
    return pd.DataFrame(
        X, columns=[f"f{i}" for i in range(n_features)], index=range(1, n_samples + 1)
    ).rename_axis("ID")


def _make_config(tmp_path: Path, **cluster_overrides) -> Config:
    defaults = dict(
        k_range=(2, 5),
        use_pca="auto",
        pca_variance_target=0.9,
        kmeans_n_init=5,
        cross_check=["agglomerative"],
        n_bootstrap=5,
        stability_threshold=0.75,
    )
    defaults.update(cluster_overrides)
    return Config(
        seed=SeedConfig(random_state=RANDOM_STATE),
        paths=PathsConfig(
            raw=Path("x"),
            processed=Path("x"),
            figures=tmp_path,
            findings=Path("x/findings.md"),
        ),
        cleaning=CleaningConfig(
            max_plausible_age=100,
            income_outlier_cap=600000,
            income_missing="impute_median",
            drop_constant_cols=[],
        ),
        features=FeaturesConfig(
            log_monetary=True,
            scaler="robust",
            encoding="scaled_pca",
            holdout_cols=["Response"],
        ),
        clustering=ClusteringConfig(**defaults),
        validation=ValidationConfig(
            alpha=0.05, multiple_testing="holm", min_expected_count=5
        ),
    )


def test_hopkins_statistic_high_for_clustered_data() -> None:
    X, _ = make_blobs(
        n_samples=100, centers=4, cluster_std=0.3, random_state=RANDOM_STATE
    )
    assert hopkins_statistic(X, random_state=RANDOM_STATE) > 0.75


def test_hopkins_statistic_near_half_for_uniform_data() -> None:
    # Data generation uses a different seed than hopkins_statistic's internal
    # RNG: reusing the same seed for both can correlate the two draws (the
    # internal sample happening to land suspiciously close to the data) and
    # produce a spuriously low H unrelated to actual cluster tendency.
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 1, size=(200, 4))
    h = hopkins_statistic(X, random_state=RANDOM_STATE)
    assert 0.3 < h < 0.65


def test_correlation_matrix_is_symmetric_with_unit_diagonal() -> None:
    df = _blobs_df()
    corr = correlation_matrix(df)
    assert np.allclose(np.diag(corr), 1.0)
    assert np.allclose(corr.values, corr.values.T)


def test_vif_flags_perfectly_collinear_column() -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    a = rng.normal(size=200)
    df = pd.DataFrame({"a": a, "b": 2 * a + 1, "independent": rng.normal(size=200)})
    table = vif_report(df).set_index("feature")
    assert table.loc["a", "VIF"] > 1000 or np.isinf(table.loc["a", "VIF"])
    assert table.loc["independent", "VIF"] < 5


def test_find_elbow_detects_obvious_knee() -> None:
    ks = [2, 3, 4, 5, 6, 7, 8]
    # sharp drop through k=4, then a shallow plateau -> elbow at 4
    inertia = [100, 60, 30, 15, 13, 11.5, 10]
    assert find_elbow(ks, inertia) == 4


def test_select_k_gap_applies_one_se_rule() -> None:
    battery = pd.DataFrame(
        {
            "k": [2, 3, 4, 5],
            "gap": [0.10, 0.35, 0.37, 0.40],
            "gap_se": [0.02, 0.02, 0.05, 0.05],
        }
    )
    # gap[3=idx1]=0.35 >= gap[4=idx2]-se[4=idx2]=0.37-0.05=0.32 -> smallest k satisfying is k=3
    assert select_k_gap(battery) == 3


def test_reconcile_k_majority_vote() -> None:
    battery = pd.DataFrame(
        {
            "k": [2, 3, 4],
            "inertia": [100, 40, 35],  # elbow -> 3
            "silhouette": [0.3, 0.6, 0.5],  # argmax -> 3
            "davies_bouldin": [1.5, 0.8, 1.2],  # argmin -> 3
            "gap": [0.1, 0.5, 0.52],
            "gap_se": [
                0.02,
                0.02,
                0.2,
            ],  # gap[3]=0.5 >= gap[4]-se[4]=0.52-0.2=0.32 -> gap picks 3
        }
    )
    k, info = reconcile_k(battery)
    assert k == 3
    assert info["votes"]["silhouette"] == 3


def test_reconcile_k_tiebreaks_on_silhouette_when_all_disagree() -> None:
    # Each method must land on a genuinely distinct k (verified against the
    # real find_elbow/select_k_gap implementations) or two methods agreeing
    # by accident would trigger the majority-vote branch instead of this one.
    battery = pd.DataFrame(
        {
            "k": [2, 3, 4, 5],
            "inertia": [100, 80, 60, 10],  # find_elbow -> 4
            "silhouette": [0.2, 0.7, 0.3, 0.1],  # argmax -> 3
            "davies_bouldin": [0.5, 1.8, 1.5, 1.9],  # argmin -> 2
            "gap": [0.1, 0.2, 0.3, 0.6],
            "gap_se": [
                0.01,
                0.01,
                0.01,
                0.01,
            ],  # rule never satisfied before last -> select_k_gap -> 5
        }
    )
    k, info = reconcile_k(battery)
    assert info["votes"] == {"elbow": 4, "silhouette": 3, "davies_bouldin": 2, "gap": 5}
    assert k == info["votes"]["silhouette"] == 3


def test_k_selection_battery_recovers_true_k_on_separated_blobs() -> None:
    df = _blobs_df(n_samples=90, centers=3, cluster_std=0.4)
    battery, models = k_selection_battery(
        df, k_range=(2, 5), random_state=RANDOM_STATE, n_init=5, n_gap_refs=5
    )
    assert list(battery["k"]) == [2, 3, 4, 5]
    assert set(models.keys()) == {2, 3, 4, 5}
    k, _ = reconcile_k(battery)
    assert k == 3


def test_apply_pca_reaches_variance_target() -> None:
    df = _blobs_df(n_features=6)
    pca_df, pca = apply_pca(df, variance_target=0.9, random_state=RANDOM_STATE)
    assert pca.explained_variance_ratio_.sum() >= 0.9
    assert pca_df.shape[1] <= 6
    assert pca_df.index.equals(df.index)


def test_bootstrap_stability_shape_and_bounds() -> None:
    df = _blobs_df(n_samples=90, centers=3, cluster_std=0.4)
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=3, n_init=5, random_state=RANDOM_STATE).fit(df.values)
    table = bootstrap_stability(
        df,
        k=3,
        reference_labels=km.labels_,
        n_bootstrap=10,
        stability_threshold=0.75,
        random_state=RANDOM_STATE,
    )
    assert set(table["cluster"]) == {0, 1, 2}
    assert table["mean_jaccard"].between(0, 1).all()
    assert set(table["status"]) <= {"stable", "doubtful", "dissolved"}
    # Bootstrap resampling with replacement leaves ~1/e of points out of any
    # given resample, which caps achievable Jaccard well below 1.0 even for
    # perfectly separable data (the literature's stability thresholds are
    # calibrated around this ceiling) -- so this only checks the signal is
    # well above chance, not close to a literal 1.0.
    assert (table["mean_jaccard"] > 0.5).all()


def test_cross_check_agreement_high_ari_on_separated_blobs() -> None:
    df = _blobs_df(n_samples=90, centers=3, cluster_std=0.3)
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=3, n_init=5, random_state=RANDOM_STATE).fit(df.values)
    result = cross_check_agreement(
        df, km.labels_, k=3, methods=["agglomerative"], random_state=RANDOM_STATE
    )
    assert result["agglomerative"] > 0.9


def test_cross_check_agreement_unknown_method_raises() -> None:
    df = _blobs_df(n_samples=30)
    with pytest.raises(ValueError, match="dbscan"):
        cross_check_agreement(
            df,
            np.zeros(30, dtype=int),
            k=2,
            methods=["dbscan"],
            random_state=RANDOM_STATE,
        )


def test_decide_pca_false_skips_pca() -> None:
    df = _blobs_df(n_samples=60, centers=3, n_features=6)
    config = ClusteringConfig(
        k_range=(2, 4),
        use_pca="false",
        pca_variance_target=0.9,
        kmeans_n_init=5,
        cross_check=["agglomerative"],
        n_bootstrap=5,
        stability_threshold=0.75,
    )
    chosen, other, reasoning, pca_model = decide_pca(df, config, RANDOM_STATE)
    assert chosen.label == "no_pca"
    assert other is None
    assert pca_model is None


def test_decide_pca_true_forces_pca() -> None:
    df = _blobs_df(n_samples=60, centers=3, n_features=6)
    config = ClusteringConfig(
        k_range=(2, 4),
        use_pca="true",
        pca_variance_target=0.9,
        kmeans_n_init=5,
        cross_check=["agglomerative"],
        n_bootstrap=5,
        stability_threshold=0.75,
    )
    chosen, other, reasoning, pca_model = decide_pca(df, config, RANDOM_STATE)
    assert chosen.label == "pca"
    assert other is None
    assert pca_model is not None


def test_decide_pca_auto_evaluates_both_paths() -> None:
    df = _blobs_df(n_samples=60, centers=3, n_features=6)
    config = ClusteringConfig(
        k_range=(2, 4),
        use_pca="auto",
        pca_variance_target=0.9,
        kmeans_n_init=5,
        cross_check=["agglomerative"],
        n_bootstrap=5,
        stability_threshold=0.75,
    )
    chosen, other, reasoning, pca_model = decide_pca(df, config, RANDOM_STATE)
    assert other is not None
    assert chosen.label in {"pca", "no_pca"}
    assert "auto" in reasoning
    assert pca_model is not None


def test_run_clustering_end_to_end_saves_figures(tmp_path: Path) -> None:
    df = _blobs_df(n_samples=90, centers=3, n_features=5)
    config = _make_config(tmp_path)
    result = run_clustering(df, config)

    assert result.chosen.k >= 2
    assert 0 <= result.hopkins <= 1
    assert "agglomerative" in result.cross_check
    assert (tmp_path / f"k_selection_battery_{result.chosen.label}.png").exists()
    assert (tmp_path / "cluster_stability.png").exists()
    assert (
        tmp_path / "pca_decision_comparison.png"
    ).exists()  # auto mode evaluates both


def test_run_clustering_rejects_categorical_columns(tmp_path: Path) -> None:
    df = _blobs_df(n_samples=30, n_features=3)
    df["cat"] = pd.Series(["a", "b"] * 15, index=df.index, dtype="category")
    config = _make_config(tmp_path)
    with pytest.raises(NotImplementedError, match="famd"):
        run_clustering(df, config)
