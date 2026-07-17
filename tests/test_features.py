"""Tests for src/features.py: engineer, hold out, encode, scale."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FeaturesConfig
from src.features import (
    EDUCATION_MAP,
    build_feature_matrix,
    encode_features,
    engineer_features,
    scale_features,
    split_holdout,
)

HOLDOUT_COLS = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
    "Response",
    "Complain",
]

SCALED_PCA_CONFIG = FeaturesConfig(
    log_monetary=True, scaler="robust", encoding="scaled_pca", holdout_cols=HOLDOUT_COLS
)
FAMD_CONFIG = FeaturesConfig(
    log_monetary=True, scaler="robust", encoding="famd", holdout_cols=HOLDOUT_COLS
)


def _make_clean_df(n: int = 5, **overrides) -> pd.DataFrame:
    """A minimal frame shaped like data.clean()'s output."""
    base = pd.DataFrame(
        {
            "ID": range(1, n + 1),
            "Year_Birth": [1980] * n,
            "Education": ["Graduation"] * n,
            "Marital_Status": ["Married"] * n,
            "Income": [50000.0] * n,
            "Kidhome": [0] * n,
            "Teenhome": [1] * n,
            "Dt_Customer": pd.to_datetime(["2013-06-15"] * n),
            "Recency": [10] * n,
            "MntWines": [100] * n,
            "MntFruits": [20] * n,
            "MntMeatProducts": [50] * n,
            "MntFishProducts": [30] * n,
            "MntSweetProducts": [10] * n,
            "MntGoldProds": [40] * n,
            "NumDealsPurchases": [2] * n,
            "NumWebPurchases": [3] * n,
            "NumCatalogPurchases": [1] * n,
            "NumStorePurchases": [4] * n,
            "NumWebVisitsMonth": [5] * n,
            "AcceptedCmp1": [0] * n,
            "AcceptedCmp2": [0] * n,
            "AcceptedCmp3": [0] * n,
            "AcceptedCmp4": [0] * n,
            "AcceptedCmp5": [0] * n,
            "Complain": [0] * n,
            "Response": [0] * n,
        }
    )
    for col, values in overrides.items():
        base[col] = values
    return base


def test_engineer_features_sets_id_index_and_drops_superseded_columns() -> None:
    engineered = engineer_features(_make_clean_df())
    assert engineered.index.name == "ID"
    for col in [
        "Year_Birth",
        "Dt_Customer",
        "Kidhome",
        "Teenhome",
        "MntWines",
        "NumWebPurchases",
    ]:
        assert col not in engineered.columns


def test_engineer_features_monetary_and_shares() -> None:
    engineered = engineer_features(_make_clean_df())
    assert (engineered["Monetary"] == 100 + 20 + 50 + 30 + 10 + 40).all()
    assert engineered["WineShare"].iloc[0] == pytest.approx(100 / 250)
    # GoldShare is intentionally excluded (dummy-trap fix): the 5 kept
    # shares plus the implied Gold remainder sum to 1.
    assert "GoldShare" not in engineered.columns
    shares = engineered[
        ["WineShare", "FruitShare", "MeatShare", "FishShare", "SweetShare"]
    ]
    gold_share = 40 / 250
    assert shares.sum(axis=1).iloc[0] == pytest.approx(1.0 - gold_share)


def test_engineer_features_frequency_and_channel_shares() -> None:
    engineered = engineer_features(_make_clean_df())
    assert (engineered["Frequency"] == 2 + 3 + 1 + 4).all()
    # StorePurchaseShare is intentionally excluded (dummy-trap fix): the 3
    # kept shares plus the implied Store remainder sum to 1.
    assert "StorePurchaseShare" not in engineered.columns
    channel_shares = engineered[
        ["WebPurchaseShare", "CatalogPurchaseShare", "DealSensitivity"]
    ]
    store_share = 4 / 10
    assert channel_shares.sum(axis=1).iloc[0] == pytest.approx(1.0 - store_share)


def test_engineer_features_zero_purchases_guards_against_division_by_zero() -> None:
    df = _make_clean_df(
        NumDealsPurchases=[0] * 5,
        NumWebPurchases=[0] * 5,
        NumCatalogPurchases=[0] * 5,
        NumStorePurchases=[0] * 5,
    )
    engineered = engineer_features(df)
    assert (engineered["Frequency"] == 0).all()
    for col in ["WebPurchaseShare", "CatalogPurchaseShare", "DealSensitivity"]:
        assert (engineered[col] == 0).all()
        assert engineered[col].notna().all()


def test_engineer_features_zero_monetary_guards_against_division_by_zero() -> None:
    df = _make_clean_df(
        MntWines=[0] * 5,
        MntFruits=[0] * 5,
        MntMeatProducts=[0] * 5,
        MntFishProducts=[0] * 5,
        MntSweetProducts=[0] * 5,
        MntGoldProds=[0] * 5,
    )
    engineered = engineer_features(df)
    assert (engineered["Monetary"] == 0).all()
    for col in ["WineShare", "FruitShare", "MeatShare", "FishShare", "SweetShare"]:
        assert (engineered[col] == 0).all()
        assert engineered[col].notna().all()


def test_engineer_features_browse_to_buy_ratio_guards_zero_web_purchases() -> None:
    df = _make_clean_df(NumWebPurchases=[0] * 5, NumWebVisitsMonth=[8] * 5)
    engineered = engineer_features(df)
    assert np.isfinite(engineered["BrowseToBuyRatio"]).all()
    assert engineered["BrowseToBuyRatio"].iloc[0] == pytest.approx(8 / 1)


def test_engineer_features_tenure_and_age() -> None:
    df = _make_clean_df(
        Dt_Customer=pd.to_datetime(
            ["2012-01-01", "2013-01-01", "2013-06-15", "2013-06-15", "2013-06-15"]
        ),
        Year_Birth=[1980, 1990, 1970, 1985, 1975],
    )
    engineered = engineer_features(df)
    reference_date = pd.Timestamp("2013-06-15")
    assert (
        engineered["Tenure"].iloc[0]
        == (reference_date - pd.Timestamp("2012-01-01")).days
    )
    assert engineered["Tenure"].iloc[2] == 0
    assert engineered["Age"].iloc[0] == 2013 - 1980


def test_engineer_features_household_and_partnered() -> None:
    df = _make_clean_df(
        Kidhome=[0, 1, 2, 0, 1],
        Teenhome=[0, 0, 1, 2, 1],
        Marital_Status=["Married", "Single", "Together", "Divorced", "Widow"],
    )
    engineered = engineer_features(df)
    assert list(engineered["Household_Size"]) == [0, 1, 3, 2, 2]
    assert list(engineered["Partnered"]) == [1, 0, 1, 0, 0]


def test_split_holdout_removes_response_columns() -> None:
    engineered = engineer_features(_make_clean_df())
    features_df, holdout_df = split_holdout(engineered, HOLDOUT_COLS)
    assert set(HOLDOUT_COLS).isdisjoint(features_df.columns)
    assert list(holdout_df.columns) == HOLDOUT_COLS
    assert features_df.index.equals(holdout_df.index)


def test_split_holdout_raises_on_missing_column() -> None:
    engineered = engineer_features(_make_clean_df())
    with pytest.raises(KeyError, match="NotAColumn"):
        split_holdout(engineered, ["NotAColumn"])


def test_encode_features_education_ordinal() -> None:
    df = _make_clean_df(Education=["Basic", "2n Cycle", "Graduation", "Master", "PhD"])
    engineered = engineer_features(df)
    features_df, _ = split_holdout(engineered, HOLDOUT_COLS)
    encoded = encode_features(features_df, SCALED_PCA_CONFIG)
    assert list(encoded["Education"]) == [
        EDUCATION_MAP[level]
        for level in ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
    ]


def test_encode_features_unknown_education_raises() -> None:
    df = _make_clean_df(Education=["Wizard School"] * 5)
    engineered = engineer_features(df)
    features_df, _ = split_holdout(engineered, HOLDOUT_COLS)
    with pytest.raises(ValueError, match="Wizard School"):
        encode_features(features_df, SCALED_PCA_CONFIG)


def test_encode_features_scaled_pca_one_hot_encodes_marital_status() -> None:
    df = _make_clean_df(
        Marital_Status=["Married", "Single", "Together", "Divorced", "Widow"]
    )
    engineered = engineer_features(df)
    features_df, _ = split_holdout(engineered, HOLDOUT_COLS)
    encoded = encode_features(features_df, SCALED_PCA_CONFIG)
    assert "Marital_Status" not in encoded.columns
    marital_dummy_cols = {c for c in encoded.columns if c.startswith("Marital_")}
    # drop_first=True: exactly 4 of the 5 categories get a dummy column;
    # the dropped one becomes the implied baseline (all-zero row).
    assert len(marital_dummy_cols) == 4
    assert marital_dummy_cols < {
        "Marital_Married",
        "Marital_Single",
        "Marital_Together",
        "Marital_Divorced",
        "Marital_Widow",
    }


def test_encode_features_famd_keeps_categorical_dtype() -> None:
    engineered = engineer_features(_make_clean_df())
    features_df, _ = split_holdout(engineered, HOLDOUT_COLS)
    encoded = encode_features(features_df, FAMD_CONFIG)
    assert encoded["Marital_Status"].dtype.name == "category"


def test_scale_features_applies_log1p_to_monetary_columns_only() -> None:
    df = _make_clean_df(Income=[10000.0, 20000.0, 30000.0, 40000.0, 50000.0])
    engineered = engineer_features(df)
    features_df, _ = split_holdout(engineered, HOLDOUT_COLS)
    encoded = encode_features(features_df, SCALED_PCA_CONFIG)
    pre_log_income = encoded["Income"].copy()
    scaled = scale_features(encoded, SCALED_PCA_CONFIG)
    # After log1p + scaling, the rank order of Income should be preserved.
    assert scaled["Income"].corr(pre_log_income, method="spearman") == pytest.approx(
        1.0
    )


def test_scale_features_output_is_all_numeric_for_scaled_pca() -> None:
    engineered = engineer_features(_make_clean_df())
    features_df, _ = split_holdout(engineered, HOLDOUT_COLS)
    encoded = encode_features(features_df, SCALED_PCA_CONFIG)
    scaled = scale_features(encoded, SCALED_PCA_CONFIG)
    assert all(pd.api.types.is_numeric_dtype(dt) for dt in scaled.dtypes)


def test_build_feature_matrix_excludes_holdout_columns() -> None:
    feature_matrix, holdout_df = build_feature_matrix(
        _make_clean_df(), SCALED_PCA_CONFIG
    )
    assert set(HOLDOUT_COLS).isdisjoint(feature_matrix.columns)
    assert list(holdout_df.columns) == HOLDOUT_COLS
    assert feature_matrix.index.name == "ID"
    assert feature_matrix.index.equals(holdout_df.index)


def test_build_feature_matrix_row_count_matches_input() -> None:
    df = _make_clean_df(n=10)
    feature_matrix, holdout_df = build_feature_matrix(df, SCALED_PCA_CONFIG)
    assert len(feature_matrix) == 10
    assert len(holdout_df) == 10
