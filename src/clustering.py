"""Cluster tendency, k-selection, PCA decision, fit, cross-check, and stability.

Pipeline (`run_clustering()`): Hopkins tendency -> multicollinearity (corr/VIF)
-> PCA-vs-no-PCA decision (each path runs its own k-selection battery, fits
KMeans at the reconciled k, and computes bootstrap stability) -> Agglomerative
cross-check against the winning path's KMeans labels. All diagnostic figures
are saved to config.paths.figures as part of this stage, since they're
tightly coupled to these computations (Stage 5's viz.py owns report/profile
visuals instead).

The gap statistic has no sklearn implementation, so it's implemented here
directly (Tibshirani et al. 2001): within-cluster dispersion is approximated
by KMeans inertia (a standard simplification), compared against inertia on
uniform-random reference datasets sampled from the feature matrix's bounding
box. Hopkins' statistic is implemented directly for the same reason (see
Stage 0 decision: pyclustertend caps pandas<2.0, incompatible with this
project's pandas==2.2.3 pin).
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import ClusteringConfig, Config

logger = logging.getLogger(__name__)

# Reference/bootstrap sub-fits don't need the same precision as the final
# fit, so they use a lighter n_init to keep the k-battery x PCA-decision x
# bootstrap-stability compute budget tractable.
_REFERENCE_N_INIT = 5
GAP_N_REFS = 10
STABILITY_DOUBTFUL_THRESHOLD = 0.6
PCA_SILHOUETTE_TIE_EPSILON = 0.02


def hopkins_statistic(
    X: np.ndarray,
    sample_ratio: float = 0.1,
    random_state: int = 42,
    min_samples: int = 5,
) -> float:
    """Hopkins statistic: how clusterable is X vs. uniform random noise?

    H near 0.5 means X looks like uniform random data (no cluster
    structure); H near 1 means strong cluster tendency; H near 0 means
    regularly (evenly) spaced data. Computed by comparing nearest-neighbor
    distances for a sample of real points against nearest-neighbor
    distances for synthetic points drawn uniformly from X's bounding box.

    Args:
        X: Feature matrix (n_samples, n_features).
        sample_ratio: Fraction of rows to sample for the test.
        random_state: Seed for the sample draw and synthetic points.
        min_samples: Floor on the sample size for small datasets.

    Returns:
        Hopkins statistic in [0, 1].
    """
    rng = np.random.default_rng(random_state)
    n, d = X.shape
    m = max(min_samples, min(int(sample_ratio * n), n - 1))

    sample_idx = rng.choice(n, size=m, replace=False)
    real_points = X[sample_idx]
    mins, maxs = X.min(axis=0), X.max(axis=0)
    synthetic_points = rng.uniform(mins, maxs, size=(m, d))

    nn = NearestNeighbors(n_neighbors=2).fit(X)
    u = nn.kneighbors(real_points, n_neighbors=2)[0][:, 1]  # skip self at index 0
    w = nn.kneighbors(synthetic_points, n_neighbors=1)[0][:, 0]

    return float(np.sum(w) / (np.sum(u) + np.sum(w)))


def correlation_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix of the feature set."""
    return X.corr()


def vif_report(X: pd.DataFrame) -> pd.DataFrame:
    """Variance Inflation Factor per feature — a multicollinearity diagnostic.

    VIF > 5 is commonly flagged as concerning, > 10 as severe; inf means
    perfect collinearity (expected here for compositional share-of-wallet
    and one-hot dummy groups, which sum to 1 by construction). High VIF
    means a feature's variance is largely explained by other features,
    inflating their shared direction's influence on Euclidean distance —
    evidence this project's PCA decision explicitly weighs.

    A constant column is added before calling statsmodels'
    `variance_inflation_factor` and excluded from the result: without an
    intercept term, the underlying regression is forced through the origin,
    which understates R² (and therefore VIF) for any feature with a nonzero
    mean — silently hiding real collinearity.

    Args:
        X: Numeric feature matrix.

    Returns:
        DataFrame with columns [feature, VIF], sorted descending.
    """
    values = np.column_stack([np.ones(len(X)), X.values])
    rows = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for i, col in enumerate(X.columns, start=1):
            rows.append({"feature": col, "VIF": variance_inflation_factor(values, i)})
    table = (
        pd.DataFrame(rows).sort_values("VIF", ascending=False).reset_index(drop=True)
    )
    n_concerning = int((table["VIF"] > 5).sum())
    logger.info(
        "VIF report: %d/%d feature(s) with VIF > 5:\n%s",
        n_concerning,
        len(table),
        table.to_string(index=False),
    )
    return table


def find_elbow(ks: list[int], values: list[float]) -> int:
    """Elbow via maximum distance from the line connecting the curve's endpoints.

    Standard simple elbow heuristic (equivalent to the core idea behind the
    `kneed` package): normalize both axes to [0, 1], draw a line from the
    first to the last point, and pick the k whose point is furthest from
    that line — the point of maximum curvature.
    """
    k_arr = np.array(ks, dtype=float)
    y_arr = np.array(values, dtype=float)
    k_norm = (k_arr - k_arr.min()) / (k_arr.max() - k_arr.min())
    y_norm = (y_arr - y_arr.min()) / (y_arr.max() - y_arr.min() + 1e-12)

    p1, p2 = np.array([k_norm[0], y_norm[0]]), np.array([k_norm[-1], y_norm[-1]])
    line_vec = (p2 - p1) / np.linalg.norm(p2 - p1)
    points = np.stack([k_norm, y_norm], axis=1) - p1
    projections = np.outer(points @ line_vec, line_vec)
    distances = np.linalg.norm(points - projections, axis=1)

    return int(ks[int(np.argmax(distances))])


def select_k_gap(battery: pd.DataFrame) -> int:
    """Tibshirani's 1-standard-error rule: smallest k with Gap(k) >= Gap(k+1) - se(k+1)."""
    ks, gaps, ses = (
        battery["k"].tolist(),
        battery["gap"].tolist(),
        battery["gap_se"].tolist(),
    )
    for i in range(len(ks) - 1):
        if gaps[i] >= gaps[i + 1] - ses[i + 1]:
            return int(ks[i])
    return int(
        ks[int(np.argmax(gaps))]
    )  # rule never satisfied in range; fall back to best gap


def k_selection_battery(
    X: pd.DataFrame,
    k_range: tuple[int, int],
    random_state: int,
    n_init: int,
    n_gap_refs: int = GAP_N_REFS,
) -> tuple[pd.DataFrame, dict[int, KMeans]]:
    """Compute elbow/silhouette/Davies-Bouldin/gap-statistic curves over k_range.

    Each k's "real data" KMeans is fit once and reused for all four metrics
    (inertia feeds both elbow and the gap statistic's Wk), so the compute
    cost is one full-precision fit per k plus `n_gap_refs` lighter reference
    fits for the gap statistic's null distribution.

    Args:
        X: Numeric feature matrix.
        k_range: Inclusive (low, high) range of k to search.
        random_state: Seed for reference-data sampling and KMeans.
        n_init: KMeans n_init for the real-data fit at each k.
        n_gap_refs: Number of uniform-random reference datasets per k.

    Returns:
        Tuple of (battery DataFrame with one row per k, dict of k -> fitted
        KMeans on the real data, for reuse by the caller).
    """
    X_values = X.values
    mins, maxs = X_values.min(axis=0), X_values.max(axis=0)
    rng = np.random.default_rng(random_state)
    ks = list(range(k_range[0], k_range[1] + 1))

    rows: list[dict] = []
    models: dict[int, KMeans] = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(
            X_values
        )
        models[k] = km
        log_wk = np.log(km.inertia_)

        log_wk_refs = []
        for _ in range(n_gap_refs):
            X_ref = rng.uniform(mins, maxs, size=X_values.shape)
            seed = int(rng.integers(0, 2**31 - 1))
            km_ref = KMeans(
                n_clusters=k, n_init=_REFERENCE_N_INIT, random_state=seed
            ).fit(X_ref)
            log_wk_refs.append(np.log(km_ref.inertia_))

        rows.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(X_values, km.labels_),
                "davies_bouldin": davies_bouldin_score(X_values, km.labels_),
                "gap": float(np.mean(log_wk_refs) - log_wk),
                "gap_se": float(np.std(log_wk_refs) * np.sqrt(1 + 1 / n_gap_refs)),
            }
        )

    battery = pd.DataFrame(rows)
    logger.info("k-selection battery computed for k in %s.", ks)
    return battery, models


def reconcile_k(battery: pd.DataFrame) -> tuple[int, dict]:
    """Reconcile the four k-selection methods into one k, with a stated rule.

    Each method casts one vote for its recommended k. If >=2 methods agree,
    that k wins. On full disagreement, silhouette breaks the tie (it
    directly measures separation vs. cohesion — the most interpretable
    criterion for marketing segments) rather than picking whichever answer
    is most convenient.

    Args:
        battery: Output of `k_selection_battery()`.

    Returns:
        Tuple of (selected_k, {"votes": {...}, "selected_k": ..., "reasoning": str}).
    """
    ks = battery["k"].tolist()
    votes = {
        "elbow": find_elbow(ks, battery["inertia"].tolist()),
        "silhouette": int(battery.loc[battery["silhouette"].idxmax(), "k"]),
        "davies_bouldin": int(battery.loc[battery["davies_bouldin"].idxmin(), "k"]),
        "gap": select_k_gap(battery),
    }
    top_k, top_count = Counter(votes.values()).most_common(1)[0]

    if top_count >= 2:
        selected_k = top_k
        reasoning = (
            f"Majority agreement (k={top_k} chosen by {top_count}/4 methods): {votes}"
        )
    else:
        selected_k = votes["silhouette"]
        reasoning = (
            f"All 4 methods disagreed ({votes}); tie-broken on silhouette (k={selected_k}) "
            "since it directly measures separation vs. cohesion."
        )

    logger.info("k-selection reconciliation: %s", reasoning)
    return selected_k, {
        "votes": votes,
        "selected_k": selected_k,
        "reasoning": reasoning,
    }


def apply_pca(
    X: pd.DataFrame, variance_target: float, random_state: int
) -> tuple[pd.DataFrame, PCA]:
    """Fit PCA to reach `variance_target` cumulative explained variance."""
    pca = PCA(
        n_components=variance_target, svd_solver="full", random_state=random_state
    )
    transformed = pca.fit_transform(X.values)
    columns = [f"PC{i + 1}" for i in range(transformed.shape[1])]
    pca_df = pd.DataFrame(transformed, index=X.index, columns=columns)
    logger.info(
        "PCA: %d component(s) explain %.1f%% variance (target %.0f%%).",
        transformed.shape[1],
        100 * pca.explained_variance_ratio_.sum(),
        100 * variance_target,
    )
    return pca_df, pca


@dataclass(frozen=True)
class PathResult:
    """k-selection, fit, and stability results for one feature matrix (PCA or not)."""

    label: str
    X: pd.DataFrame
    battery: pd.DataFrame
    k: int
    k_reconciliation: dict
    kmeans: KMeans
    silhouette: float
    stability_table: pd.DataFrame
    mean_stability: float


def bootstrap_stability(
    X: pd.DataFrame,
    k: int,
    reference_labels: np.ndarray,
    n_bootstrap: int,
    stability_threshold: float,
    random_state: int,
) -> pd.DataFrame:
    """Clusterwise bootstrap stability via best-match Jaccard similarity.

    Standard clusterboot-style approach (Hennig 2007): for each bootstrap
    resample, refit KMeans(k), then match each reference cluster to its
    best-matching bootstrap cluster by Jaccard similarity over original row
    indices. A reference cluster's stability is the mean of its best-match
    Jaccard across all resamples.

    Args:
        X: Numeric feature matrix used for the reference fit.
        k: Number of clusters.
        reference_labels: Cluster labels from the reference (full-data) fit.
        n_bootstrap: Number of bootstrap resamples.
        stability_threshold: >= this is "stable" (convention: 0.6-threshold
            is "doubtful", below 0.6 is "dissolved").
        random_state: Seed for resampling and bootstrap KMeans fits.

    Returns:
        DataFrame with columns [cluster, mean_jaccard, status].
    """
    rng = np.random.default_rng(random_state)
    n = len(X)
    X_values = X.values
    reference_sets = {
        c: set(np.where(reference_labels == c)[0]) for c in np.unique(reference_labels)
    }
    jaccard_scores: dict[int, list[float]] = {c: [] for c in reference_sets}

    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        seed = int(rng.integers(0, 2**31 - 1))
        boot_labels = KMeans(
            n_clusters=k, n_init=_REFERENCE_N_INIT, random_state=seed
        ).fit_predict(X_values[sample_idx])
        boot_sets = {
            bc: set(sample_idx[boot_labels == bc]) for bc in np.unique(boot_labels)
        }

        for c, ref_set in reference_sets.items():
            best = max(
                (
                    len(ref_set & bs) / len(ref_set | bs)
                    for bs in boot_sets.values()
                    if ref_set | bs
                ),
                default=0.0,
            )
            jaccard_scores[c].append(best)

    rows = []
    for c, scores in jaccard_scores.items():
        mean_j = float(np.mean(scores))
        status = (
            "stable"
            if mean_j >= stability_threshold
            else "doubtful"
            if mean_j >= STABILITY_DOUBTFUL_THRESHOLD
            else "dissolved"
        )
        rows.append({"cluster": int(c), "mean_jaccard": mean_j, "status": status})

    table = pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)
    logger.info(
        "Bootstrap stability (%d reps):\n%s", n_bootstrap, table.to_string(index=False)
    )
    return table


def _evaluate_path(
    X: pd.DataFrame, config: ClusteringConfig, random_state: int, label: str
) -> PathResult:
    """Run the k-selection battery, fit, and bootstrap stability for one feature matrix."""
    battery, models = k_selection_battery(
        X, config.k_range, random_state, config.kmeans_n_init
    )
    k, k_reconciliation = reconcile_k(battery)
    kmeans = models[k]
    silhouette = silhouette_score(X.values, kmeans.labels_)
    stability_table = bootstrap_stability(
        X,
        k,
        kmeans.labels_,
        config.n_bootstrap,
        config.stability_threshold,
        random_state,
    )
    mean_stability = float(stability_table["mean_jaccard"].mean())
    logger.info(
        "Path '%s': k=%d, silhouette=%.3f, mean_stability=%.3f",
        label,
        k,
        silhouette,
        mean_stability,
    )
    return PathResult(
        label=label,
        X=X,
        battery=battery,
        k=k,
        k_reconciliation=k_reconciliation,
        kmeans=kmeans,
        silhouette=silhouette,
        stability_table=stability_table,
        mean_stability=mean_stability,
    )


def decide_pca(
    X: pd.DataFrame, config: ClusteringConfig, random_state: int
) -> tuple[PathResult, PathResult | None, str, PCA | None]:
    """Decide whether to cluster on X directly or on its PCA projection.

    config.use_pca controls the mode:
      - "false": always cluster on X.
      - "true": always cluster on the PCA projection.
      - "auto": evaluate both paths (each with its own k-selection battery
        and bootstrap stability) and keep the higher-silhouette path; ties
        within PCA_SILHOUETTE_TIE_EPSILON break on mean bootstrap stability.
        Caveat, stated explicitly per CLAUDE.md: PCA maximizes variance, not
        cluster separability, so this comparison — not the variance-target
        alone — is what justifies the choice.

    Returns:
        Tuple of (chosen, other_or_None, reasoning, pca_model_or_None).
    """
    if config.use_pca == "false":
        chosen = _evaluate_path(X, config, random_state, "no_pca")
        return (
            chosen,
            None,
            "use_pca=false (config): PCA skipped by explicit configuration.",
            None,
        )

    pca_df, pca_model = apply_pca(X, config.pca_variance_target, random_state)

    if config.use_pca == "true":
        chosen = _evaluate_path(pca_df, config, random_state, "pca")
        return (
            chosen,
            None,
            "use_pca=true (config): PCA applied by explicit configuration.",
            pca_model,
        )

    no_pca_result = _evaluate_path(X, config, random_state, "no_pca")
    pca_result = _evaluate_path(pca_df, config, random_state, "pca")

    if (
        abs(no_pca_result.silhouette - pca_result.silhouette)
        < PCA_SILHOUETTE_TIE_EPSILON
    ):
        chosen, other = (
            (no_pca_result, pca_result)
            if no_pca_result.mean_stability >= pca_result.mean_stability
            else (pca_result, no_pca_result)
        )
        reasoning = (
            f"use_pca=auto: silhouette near-tied (no_pca={no_pca_result.silhouette:.3f}, "
            f"pca={pca_result.silhouette:.3f}); tie-broken on mean bootstrap stability "
            f"(no_pca={no_pca_result.mean_stability:.3f}, pca={pca_result.mean_stability:.3f}). "
            f"Chose '{chosen.label}'. Caveat: PCA maximizes variance, not cluster separability."
        )
    else:
        chosen, other = (
            (no_pca_result, pca_result)
            if no_pca_result.silhouette > pca_result.silhouette
            else (pca_result, no_pca_result)
        )
        reasoning = (
            f"use_pca=auto: chose '{chosen.label}' by higher silhouette "
            f"(no_pca={no_pca_result.silhouette:.3f}, pca={pca_result.silhouette:.3f}). "
            f"Caveat: PCA maximizes variance, not cluster separability."
        )

    logger.info(reasoning)
    return chosen, other, reasoning, pca_model


def cross_check_agreement(
    X: pd.DataFrame,
    reference_labels: np.ndarray,
    k: int,
    methods: list[str],
    random_state: int,
) -> dict[str, float]:
    """Fit each cross-check method and score agreement with KMeans via adjusted Rand index.

    Args:
        X: Feature matrix the reference (KMeans) labels came from.
        reference_labels: KMeans cluster labels.
        k: Number of clusters.
        methods: Names from config.clustering.cross_check ("agglomerative", "gmm").
        random_state: Seed for methods that use one (GMM).

    Returns:
        Dict of method name -> adjusted Rand index vs. KMeans.
    """
    results: dict[str, float] = {}
    for method in methods:
        if method == "agglomerative":
            labels = AgglomerativeClustering(n_clusters=k).fit_predict(X.values)
        elif method == "gmm":
            labels = GaussianMixture(
                n_components=k, random_state=random_state
            ).fit_predict(X.values)
        else:
            raise ValueError(f"Unknown cross_check method: {method!r}")
        ari = adjusted_rand_score(reference_labels, labels)
        results[method] = ari
        logger.info("Cross-check %s vs KMeans: adjusted Rand index=%.3f", method, ari)
    return results


def _save_fig(fig: plt.Figure, path: Path) -> Path:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path


def plot_k_selection_battery(
    battery: pd.DataFrame, selected_k: int, figures_dir: Path, label: str
) -> Path:
    """Save a 2x2 panel of the elbow/silhouette/Davies-Bouldin/gap curves."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    specs = [
        ("inertia", "Elbow (inertia)"),
        ("silhouette", "Silhouette score"),
        ("davies_bouldin", "Davies-Bouldin (lower better)"),
        ("gap", "Gap statistic"),
    ]
    for ax, (col, title) in zip(axes.flat, specs, strict=True):
        ax.plot(battery["k"], battery[col], marker="o")
        ax.axvline(
            selected_k,
            color="red",
            linestyle="--",
            alpha=0.6,
            label=f"selected k={selected_k}",
        )
        ax.set_xlabel("k")
        ax.set_title(title)
        ax.legend()
    fig.suptitle(f"k-selection battery ({label})")
    return _save_fig(fig, figures_dir / f"k_selection_battery_{label}.png")


def plot_pca_variance(pca: PCA, variance_target: float, figures_dir: Path) -> Path:
    """Save the PCA cumulative explained-variance curve."""
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
    ax.axhline(
        variance_target,
        color="red",
        linestyle="--",
        label=f"target={variance_target:.0%}",
    )
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA explained variance")
    ax.legend()
    return _save_fig(fig, figures_dir / "pca_explained_variance.png")


def plot_pca_comparison(
    chosen: PathResult, other: PathResult, figures_dir: Path
) -> Path:
    """Save a bar chart comparing silhouette and mean stability, PCA vs no-PCA."""
    labels = [chosen.label, other.label]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(
        x - width / 2, [chosen.silhouette, other.silhouette], width, label="Silhouette"
    )
    ax.bar(
        x + width / 2,
        [chosen.mean_stability, other.mean_stability],
        width,
        label="Mean stability",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title(f"PCA vs no-PCA comparison (chosen: {chosen.label})")
    ax.legend()
    return _save_fig(fig, figures_dir / "pca_decision_comparison.png")


def plot_cluster_stability(
    stability_table: pd.DataFrame, stability_threshold: float, figures_dir: Path
) -> Path:
    """Save a bar chart of per-cluster bootstrap stability, colored by status."""
    status_colors = {
        "stable": "tab:green",
        "doubtful": "tab:orange",
        "dissolved": "tab:red",
    }
    colors = stability_table["status"].map(status_colors)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(
        stability_table["cluster"].astype(str),
        stability_table["mean_jaccard"],
        color=colors,
    )
    ax.axhline(
        stability_threshold,
        color="black",
        linestyle="--",
        alpha=0.6,
        label=f"stable >= {stability_threshold}",
    )
    ax.axhline(
        STABILITY_DOUBTFUL_THRESHOLD,
        color="gray",
        linestyle=":",
        alpha=0.6,
        label="doubtful >= 0.6",
    )
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Mean bootstrap Jaccard")
    ax.set_title("Cluster stability")
    ax.legend()
    return _save_fig(fig, figures_dir / "cluster_stability.png")


@dataclass(frozen=True)
class ClusteringResult:
    """Everything Stage 4/5 need from clustering: chosen labels plus every diagnostic."""

    hopkins: float
    correlation: pd.DataFrame
    vif: pd.DataFrame
    chosen: PathResult
    other: PathResult | None
    pca_reasoning: str
    pca_model: PCA | None
    cross_check: dict[str, float]


def run_clustering(X: pd.DataFrame, config: Config) -> ClusteringResult:
    """Full Stage 3 pipeline: tendency, multicollinearity, PCA decision, fit, cross-check, stability.

    Saves all diagnostic figures to config.paths.figures as a side effect.

    Args:
        X: Numeric feature matrix from `features.build_feature_matrix()`.
        config: Full validated pipeline config.

    Returns:
        ClusteringResult with the winning path's labels and every diagnostic
        needed for reports/findings.md.

    Raises:
        NotImplementedError: If X has categorical-dtype columns (the "famd"
            encoding path) — not implemented; config/config.yaml currently
            defaults to encoding="scaled_pca", which this module supports.
    """
    if any(dt.name == "category" for dt in X.dtypes):
        raise NotImplementedError(
            "Categorical column(s) found (features.encoding='famd'); FAMD-based "
            "clustering is not implemented. config/config.yaml currently defaults "
            "to encoding='scaled_pca', which this module supports."
        )

    random_state = config.seed.random_state
    cconfig = config.clustering
    figures_dir = config.paths.figures
    figures_dir.mkdir(parents=True, exist_ok=True)

    hopkins = hopkins_statistic(X.values, random_state=random_state)
    if hopkins < STABILITY_DOUBTFUL_THRESHOLD:
        logger.warning(
            "Weak cluster tendency (Hopkins=%.3f, ~0.5 is random). Proceeding, but "
            "resulting segments should be treated cautiously.",
            hopkins,
        )
    else:
        logger.info(
            "Cluster tendency: Hopkins=%.3f (above the ~0.5 random baseline).", hopkins
        )

    correlation = correlation_matrix(X)
    vif = vif_report(X)

    chosen, other, pca_reasoning, pca_model = decide_pca(X, cconfig, random_state)
    cross_check = cross_check_agreement(
        chosen.X, chosen.kmeans.labels_, chosen.k, cconfig.cross_check, random_state
    )

    plot_k_selection_battery(chosen.battery, chosen.k, figures_dir, chosen.label)
    if pca_model is not None:
        plot_pca_variance(pca_model, cconfig.pca_variance_target, figures_dir)
    if other is not None:
        plot_pca_comparison(chosen, other, figures_dir)
    plot_cluster_stability(
        chosen.stability_table, cconfig.stability_threshold, figures_dir
    )

    logger.info(
        "Stage 3 complete: chosen=%s, k=%d, silhouette=%.3f, mean_stability=%.3f, cross_check=%s",
        chosen.label,
        chosen.k,
        chosen.silhouette,
        chosen.mean_stability,
        cross_check,
    )
    return ClusteringResult(
        hopkins=hopkins,
        correlation=correlation,
        vif=vif,
        chosen=chosen,
        other=other,
        pca_reasoning=pca_reasoning,
        pca_model=pca_model,
        cross_check=cross_check,
    )
