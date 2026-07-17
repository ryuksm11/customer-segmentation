"""Engineer, encode, and scale features; hold out campaign-response columns.

Pipeline: `engineer_features()` derives RFM/tenure/household/channel-mix/
engagement features from the cleaned frame (data.clean() output) and drops
the raw columns each derived feature supersedes, so the resulting frame
doubles as the "original, un-transformed features" Stage 5 profiling needs.
`split_holdout()` is the integrity gate the project's central claim rests
on: campaign-response columns are physically removed into a separate frame
before any encoding or scaling happens. `encode_features()` then handles
Education/Marital_Status, and `scale_features()` applies log1p + the
configured scaler. `build_feature_matrix()` orchestrates all four.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import FeaturesConfig

logger = logging.getLogger(__name__)

MONETARY_COLS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]
PURCHASE_COLS = [
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "NumDealsPurchases",
]
PARTNERED_STATUSES = ("Married", "Together")

# Category label used to name each spend column's share-of-wallet feature,
# e.g. MntWines -> WineShare. MntGoldProds is excluded: with 6 shares
# summing to 1 by construction, keeping all 6 guarantees perfect
# multicollinearity (VIF=inf) -- the classic compositional-data "dummy
# trap". Gold's share is still fully recoverable as 1 - sum(the other 5).
_SHARE_LABELS = {
    "MntWines": "Wine",
    "MntFruits": "Fruit",
    "MntMeatProducts": "Meat",
    "MntFishProducts": "Fish",
    "MntSweetProducts": "Sweet",
}

# Raw columns superseded by a derived feature — dropped at the end of
# engineer_features() once their information has been captured. Marital_Status
# is NOT here: it feeds both the Partnered flag and its own encoded feature.
_DROP_AFTER_ENGINEERING = [
    "Year_Birth",
    "Dt_Customer",
    "Kidhome",
    "Teenhome",
    *MONETARY_COLS,
    *PURCHASE_COLS,
    "NumWebVisitsMonth",
]

# Post-engineering, only Income and total spend remain dollar-denominated;
# the Mnt* category columns are gone, replaced by [0, 1]-bounded shares.
LOG_MONETARY_COLS = ["Income", "Monetary"]

EDUCATION_ORDER = ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
EDUCATION_MAP = {level: rank for rank, level in enumerate(EDUCATION_ORDER)}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive RFM, tenure, household, channel-mix, and engagement features.

    Operates on the cleaned frame from `data.clean()` (parsed Dt_Customer,
    validated Income/Marital_Status/Year_Birth). ID becomes the index.
    Nothing here is log-transformed, scaled, or encoded, so the returned
    frame is also the "original, un-transformed features" Stage 5 profiling
    needs — callers that want that view should call this function directly
    rather than re-deriving it.

    Args:
        df: Cleaned DataFrame from `data.clean()`.

    Returns:
        DataFrame indexed by ID with derived features added and the raw
        columns they supersede dropped. Campaign-response (holdout) columns
        pass through untouched — `split_holdout()` removes those next.
    """
    df = df.set_index("ID").copy()

    df["Monetary"] = df[MONETARY_COLS].sum(axis=1)
    for mnt_col, label in _SHARE_LABELS.items():
        df[f"{label}Share"] = np.where(
            df["Monetary"] > 0, df[mnt_col] / df["Monetary"], 0.0
        )

    df["Frequency"] = df[PURCHASE_COLS].sum(axis=1)
    # StorePurchaseShare is excluded for the same dummy-trap reason as
    # GoldShare above: Web + Catalog + Store + Deal shares sum to 1, so
    # Store's share is fully recoverable as 1 - sum(the other 3). Store
    # (not Deal) is the one dropped so CLAUDE.md's explicitly named
    # "deal-sensitivity share" feature stays in the matrix.
    df["WebPurchaseShare"] = np.where(
        df["Frequency"] > 0, df["NumWebPurchases"] / df["Frequency"], 0.0
    )
    df["CatalogPurchaseShare"] = np.where(
        df["Frequency"] > 0, df["NumCatalogPurchases"] / df["Frequency"], 0.0
    )
    df["DealSensitivity"] = np.where(
        df["Frequency"] > 0, df["NumDealsPurchases"] / df["Frequency"], 0.0
    )

    # +1 Laplace smoothing guards zero web purchases without a branch: a
    # customer with many visits and zero purchases still gets a large,
    # finite "browser" score instead of a division error or inf.
    df["BrowseToBuyRatio"] = df["NumWebVisitsMonth"] / (df["NumWebPurchases"] + 1)

    reference_date = df["Dt_Customer"].max()
    df["Tenure"] = (reference_date - df["Dt_Customer"]).dt.days
    df["Age"] = reference_date.year - df["Year_Birth"]

    df["Household_Size"] = df["Kidhome"] + df["Teenhome"]
    df["Partnered"] = df["Marital_Status"].isin(PARTNERED_STATUSES).astype(int)

    df = df.drop(columns=_DROP_AFTER_ENGINEERING)
    logger.info(
        "Engineered %d feature(s); dropped %d superseded raw column(s).",
        len(df.columns),
        len(_DROP_AFTER_ENGINEERING),
    )
    return df


def split_holdout(
    df: pd.DataFrame, holdout_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Physically remove campaign-response columns into a separate frame.

    This is the integrity gate from CLAUDE.md: everything downstream of
    this call (encoding, scaling, clustering) never sees campaign-response
    data. The held-out frame shares the same ID index so validation.py can
    re-join it later.

    Args:
        df: Engineered feature frame, indexed by ID, still containing
            `holdout_cols`.
        holdout_cols: Column names to remove (config.features.holdout_cols).

    Returns:
        Tuple of (features_df, holdout_df), both indexed by ID.

    Raises:
        KeyError: If any holdout_cols is missing — silently proceeding
            would mean the "response never touches clustering" guarantee
            isn't actually being enforced.
    """
    missing = [col for col in holdout_cols if col not in df.columns]
    if missing:
        raise KeyError(
            f"holdout_cols not found in frame, cannot enforce hold-out gate: {missing}"
        )

    holdout_df = df[holdout_cols].copy()
    features_df = df.drop(columns=holdout_cols)
    logger.info(
        "Held out %d response column(s) keyed by ID: %s",
        len(holdout_cols),
        holdout_cols,
    )
    return features_df, holdout_df


def encode_features(df: pd.DataFrame, config: FeaturesConfig) -> pd.DataFrame:
    """Ordinal-encode Education; handle Marital_Status per config.encoding.

    Education has a natural order (Basic < 2n Cycle < Graduation < Master <
    PhD) so it maps to a single ordinal integer. Marital_Status has no
    natural order (nominal), which creates a mixed continuous/categorical
    feature space — Euclidean distance on one-hot dummies isn't a
    statistically clean way to compare categories, but a maintained
    alternative library for this dataset's scale is worth the simplicity
    trade-off for the default path. `config.features.encoding` exposes
    both:
      - "scaled_pca": one-hot encode Marital_Status; `scale_features()`
        then scales the resulting dummies along with everything else
        (a known simplification — see module docstring).
      - "famd": leave Marital_Status as `category` dtype so clustering.py's
        Factor Analysis of Mixed Data (prince.FAMD) can handle continuous
        and categorical variables jointly instead.

    Args:
        df: Feature frame (post `split_holdout()`), indexed by ID.
        config: Feature config from config/config.yaml.

    Returns:
        DataFrame with Education as an ordinal int and Marital_Status
        encoded per `config.encoding`.
    """
    unknown = set(df["Education"].unique()) - set(EDUCATION_MAP)
    if unknown:
        raise ValueError(f"Unrecognized Education categories: {sorted(unknown)}")

    df = df.copy()
    df["Education"] = df["Education"].map(EDUCATION_MAP)

    if config.encoding == "scaled_pca":
        # drop_first=True avoids the dummy-variable trap: with all 5
        # categories one-hot encoded, they'd sum to 1 for every row,
        # guaranteeing perfect multicollinearity (VIF=inf). The dropped
        # category becomes the implied baseline (every-dummy-0 row).
        df = pd.get_dummies(
            df,
            columns=["Marital_Status"],
            prefix="Marital",
            dtype=float,
            drop_first=True,
        )
        logger.info(
            "One-hot encoded Marital_Status (drop_first=True) for the scaled_pca "
            "path (mixed-type caveat: dummies will be scaled alongside continuous "
            "features)."
        )
    elif config.encoding == "famd":
        df["Marital_Status"] = df["Marital_Status"].astype("category")
        logger.info("Kept Marital_Status as categorical dtype for the famd path.")
    else:
        raise ValueError(
            f"Unknown encoding: {config.encoding!r}"
        )  # unreachable; config.py validates this

    return df


def scale_features(df: pd.DataFrame, config: FeaturesConfig) -> pd.DataFrame:
    """Apply log1p to monetary columns, then scale all numeric columns.

    Monetary/income features are right-skewed with a heavy tail, so log1p
    runs first to keep large spenders from dominating Euclidean distance;
    scaling (Robust by default — see config.features.scaler) runs after, on
    every numeric column, so all features contribute on a comparable scale.
    Categorical-dtype columns (the famd encoding path) are left untouched;
    clustering.py's FAMD step normalizes them internally.

    Args:
        df: Feature frame post `encode_features()`, indexed by ID.
        config: Feature config from config/config.yaml.

    Returns:
        DataFrame with monetary columns log1p-transformed and all numeric
        columns scaled.
    """
    df = df.copy()

    if config.log_monetary:
        cols = [c for c in LOG_MONETARY_COLS if c in df.columns]
        df[cols] = np.log1p(df[cols])
        logger.info("Applied log1p to monetary column(s): %s", cols)

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    scaler_cls = RobustScaler if config.scaler == "robust" else StandardScaler
    scaler = scaler_cls()
    df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    logger.info(
        "Scaled %d numeric column(s) with %s.", len(numeric_cols), scaler_cls.__name__
    )

    return df


def build_feature_matrix(
    df: pd.DataFrame, config: FeaturesConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Engineer, hold out, encode, and scale — the full Stage 2 pipeline.

    Args:
        df: Cleaned DataFrame from `data.clean()`.
        config: Feature config from config/config.yaml.

    Returns:
        Tuple of (feature_matrix, holdout_frame), both indexed by ID.
        `feature_matrix` is ready for clustering.py; `holdout_frame` is not
        touched again until validation.py re-joins it by ID.
    """
    engineered = engineer_features(df)
    features_df, holdout_df = split_holdout(engineered, config.holdout_cols)
    encoded = encode_features(features_df, config)
    scaled = scale_features(encoded, config)
    logger.info(
        "Built feature matrix: %d rows x %d columns (encoding=%s).",
        len(scaled),
        len(scaled.columns),
        config.encoding,
    )
    return scaled, holdout_df
