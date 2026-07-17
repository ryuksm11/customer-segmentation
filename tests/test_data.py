"""Tests for src/data.py: load_raw, audit, and clean."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import CleaningConfig
from src.data import audit, clean, load_raw

CONFIG = CleaningConfig(
    max_plausible_age=100,
    income_outlier_cap=600000,
    income_missing="impute_median",
    drop_constant_cols=["Z_CostContact", "Z_Revenue"],
)


def _make_df(**overrides) -> pd.DataFrame:
    """A minimal valid frame (no issues) with columns clean()/audit() touch."""
    base = pd.DataFrame(
        {
            "ID": [1, 2, 3, 4],
            "Year_Birth": [1980, 1975, 1990, 1985],
            "Marital_Status": ["Married", "Single", "Together", "Divorced"],
            "Income": [50000.0, 60000.0, 45000.0, 70000.0],
            "Dt_Customer": ["01-01-2013", "15-06-2013", "20-03-2014", "10-11-2013"],
            "Z_CostContact": [3, 3, 3, 3],
            "Z_Revenue": [11, 11, 11, 11],
        }
    )
    for col, values in overrides.items():
        base[col] = values
    return base


def test_load_raw_parses_tab_separated(tmp_path: Path) -> None:
    csv_path = tmp_path / "raw.csv"
    csv_path.write_text("ID\tIncome\n1\t50000\n2\t60000\n")
    df = load_raw(csv_path)
    assert list(df.columns) == ["ID", "Income"]
    assert len(df) == 2


def test_audit_flags_only_constant_columns_when_otherwise_clean() -> None:
    # _make_df() includes Z_CostContact/Z_Revenue (constant by construction)
    # but no missing/outlier/impossible/junk values elsewhere.
    audit_table = audit(_make_df(), CONFIG)
    assert list(audit_table["column"]) == ["Z_CostContact, Z_Revenue"]


def test_audit_reports_rows_affected() -> None:
    df = _make_df(
        Income=[50000.0, None, 700000.0, 60000.0],
        Year_Birth=[1980, 1900, 1990, 1985],
        Marital_Status=["Married", "YOLO", "Together", "Alone"],
    )
    audit_table = audit(df, CONFIG)
    assert (
        audit_table.loc[audit_table["issue"].str.contains("Missing"), "rows_affected"]
        == 1
    ).all()
    assert (
        audit_table.loc[audit_table["issue"].str.contains("outlier"), "rows_affected"]
        == 1
    ).all()
    by_issue = audit_table.set_index("column")["rows_affected"]
    assert by_issue["Year_Birth"] == 1
    assert by_issue["Marital_Status"] == 2


def test_clean_drops_constant_columns() -> None:
    cleaned = clean(_make_df(), CONFIG)
    assert "Z_CostContact" not in cleaned.columns
    assert "Z_Revenue" not in cleaned.columns


def test_clean_parses_dt_customer_to_datetime() -> None:
    cleaned = clean(_make_df(), CONFIG)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["Dt_Customer"])
    assert cleaned["Dt_Customer"].iloc[0] == pd.Timestamp("2013-01-01")


def test_clean_removes_impossible_ages() -> None:
    df = _make_df(Year_Birth=[1980, 1900, 1893, 1985])
    cleaned = clean(df, CONFIG)
    assert cleaned["Year_Birth"].min() >= 1914  # reference year 2014 - 100
    assert len(cleaned) == 2


def test_clean_removes_income_outliers() -> None:
    df = _make_df(Income=[50000.0, 700000.0, 45000.0, 60000.0])
    cleaned = clean(df, CONFIG)
    assert (cleaned["Income"] <= 600000).all()
    assert len(cleaned) == 3


def test_clean_imputes_missing_income_with_median() -> None:
    df = _make_df(Income=[50000.0, None, 45000.0, 70000.0])
    cleaned = clean(df, CONFIG)
    assert len(cleaned) == 4
    assert not cleaned["Income"].isna().any()
    expected_median = pd.Series([50000.0, 45000.0, 70000.0]).median()
    assert cleaned["Income"].iloc[1] == pytest.approx(expected_median)


def test_clean_drops_missing_income_when_configured() -> None:
    drop_config = CleaningConfig(
        max_plausible_age=100,
        income_outlier_cap=600000,
        income_missing="drop",
        drop_constant_cols=["Z_CostContact", "Z_Revenue"],
    )
    df = _make_df(Income=[50000.0, None, 45000.0, 70000.0])
    cleaned = clean(df, drop_config)
    assert len(cleaned) == 3
    assert not cleaned["Income"].isna().any()


def test_clean_remaps_junk_marital_status_to_valid_classes() -> None:
    df = _make_df(Marital_Status=["YOLO", "Absurd", "Alone", "Married"])
    cleaned = clean(df, CONFIG)
    valid_classes = {"Married", "Together", "Single", "Divorced", "Widow"}
    assert set(cleaned["Marital_Status"].unique()) <= valid_classes
    assert len(cleaned) == 4  # remapped, not dropped


def test_clean_resets_index() -> None:
    df = _make_df(Year_Birth=[1980, 1900, 1990, 1985])
    cleaned = clean(df, CONFIG)
    assert list(cleaned.index) == list(range(len(cleaned)))
