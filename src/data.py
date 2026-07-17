"""Load, audit, and clean the raw customer personality dataset.

`audit()` is read-only: it detects each known data-quality issue against the
raw frame and logs it with the fix `clean()` will apply, so the two never
drift out of sync. `clean()` then applies fixes in an order chosen so row
removals happen before any imputation — imputed statistics (e.g. the Income
median) should not be distorted by rows that are about to be dropped anyway.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src.config import CleaningConfig

logger = logging.getLogger(__name__)

DT_CUSTOMER_FORMAT = "%d-%m-%Y"

# "Alone" is a genuine self-described status, semantically equivalent to
# Single. "YOLO"/"Absurd" carry no real marital-status signal at all — they
# are joke entries — but CLAUDE.md's cleaning spec calls for consolidating
# all junk categories into valid classes rather than dropping rows, so both
# are mapped to the modal valid class (Single) as a transparent labeling
# convention, not an inferred fact. This affects 7 of 2240 rows (0.3%).
MARITAL_STATUS_MAP: dict[str, str] = {
    "Married": "Married",
    "Together": "Together",
    "Single": "Single",
    "Divorced": "Divorced",
    "Widow": "Widow",
    "Alone": "Single",
    "YOLO": "Single",
    "Absurd": "Single",
}
JUNK_MARITAL_CATEGORIES = ("Alone", "YOLO", "Absurd")


@dataclass(frozen=True)
class AuditIssue:
    """One row of the audit summary table: an issue and its planned fix."""

    issue: str
    column: str
    rows_affected: int
    fix: str


def load_raw(path: str | Path) -> pd.DataFrame:
    """Load the tab-separated customer personality CSV.

    The source file is tab-separated, not comma — pandas' default
    `read_csv` would silently parse it into a single garbage column without
    `sep="\\t"`.

    Args:
        path: Path to marketing_campaign.csv.

    Returns:
        The raw DataFrame, unmodified.
    """
    df = pd.read_csv(path, sep="\t")
    logger.info("Loaded %d rows, %d columns from %s", len(df), len(df.columns), path)
    return df


def audit(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Detect known data-quality issues in the raw frame and log each one.

    Read-only: does not modify `df`. Each issue found is logged immediately
    and also returned as a row in the summary table for reports/findings.md.

    Args:
        df: Raw (or pre-cleaning) DataFrame.
        config: Cleaning thresholds/rules from config/config.yaml.

    Returns:
        DataFrame with columns [issue, column, rows_affected, fix], one row
        per issue found. Empty if no issues are detected.
    """
    issues: list[AuditIssue] = []

    constant_cols = _find_constant_columns(df, config.drop_constant_cols)
    if constant_cols:
        issues.append(
            AuditIssue(
                issue="Zero-variance column(s)",
                column=", ".join(constant_cols),
                rows_affected=len(df),
                fix=f"Drop column(s): {', '.join(constant_cols)}",
            )
        )

    if "Income" in df.columns:
        n_missing_income = int(df["Income"].isna().sum())
        if n_missing_income:
            fix = (
                "impute median"
                if config.income_missing == "impute_median"
                else "drop rows"
            )
            issues.append(
                AuditIssue(
                    issue="Missing Income",
                    column="Income",
                    rows_affected=n_missing_income,
                    fix=fix,
                )
            )

        n_income_outliers = int((df["Income"] > config.income_outlier_cap).sum())
        if n_income_outliers:
            issues.append(
                AuditIssue(
                    issue=f"Income outlier(s) > {config.income_outlier_cap:,.0f}",
                    column="Income",
                    rows_affected=n_income_outliers,
                    fix="Remove row(s) (extreme outlier, not capped — see clean() docstring)",
                )
            )

    if "Dt_Customer" in df.columns and "Year_Birth" in df.columns:
        reference_year = _reference_year(df)
        age = reference_year - df["Year_Birth"]
        n_impossible_ages = int((age > config.max_plausible_age).sum())
        if n_impossible_ages:
            issues.append(
                AuditIssue(
                    issue=(
                        f"Implied age > {config.max_plausible_age} "
                        f"(reference year {reference_year})"
                    ),
                    column="Year_Birth",
                    rows_affected=n_impossible_ages,
                    fix="Remove row(s)",
                )
            )

    if "Marital_Status" in df.columns:
        n_junk_marital = int(df["Marital_Status"].isin(JUNK_MARITAL_CATEGORIES).sum())
        if n_junk_marital:
            issues.append(
                AuditIssue(
                    issue=f"Junk Marital_Status categories {JUNK_MARITAL_CATEGORIES}",
                    column="Marital_Status",
                    rows_affected=n_junk_marital,
                    fix="Remap to valid classes (see MARITAL_STATUS_MAP)",
                )
            )

    audit_table = pd.DataFrame([asdict(issue) for issue in issues])
    if audit_table.empty:
        audit_table = pd.DataFrame(columns=["issue", "column", "rows_affected", "fix"])

    logger.info(
        "Audit found %d issue(s):\n%s", len(issues), audit_table.to_string(index=False)
    )
    return audit_table


def clean(df: pd.DataFrame, config: CleaningConfig) -> pd.DataFrame:
    """Apply the fixes documented by `audit()` and return the cleaned frame.

    Fix order: drop constant columns, parse Dt_Customer (needed as the age
    reference year), remove impossible ages, remove income outliers, handle
    missing income, remap junk Marital_Status categories. Removals happen
    before imputation so the Income median isn't computed over rows that
    are about to be dropped anyway.

    Args:
        df: Raw DataFrame from `load_raw()`.
        config: Cleaning thresholds/rules from config/config.yaml.

    Returns:
        Cleaned DataFrame with a reset integer index.
    """
    n_start = len(df)
    df = df.copy()

    constant_cols = _find_constant_columns(df, config.drop_constant_cols)
    if constant_cols:
        df = df.drop(columns=constant_cols)
        logger.info("Dropped zero-variance column(s): %s", constant_cols)

    df["Dt_Customer"] = _parse_dt_customer(df["Dt_Customer"])
    reference_year = _reference_year(df)
    logger.info(
        "Parsed Dt_Customer to datetime (%s); reference year for age = %d",
        DT_CUSTOMER_FORMAT,
        reference_year,
    )

    age = reference_year - df["Year_Birth"]
    impossible_mask = age > config.max_plausible_age
    n_impossible = int(impossible_mask.sum())
    if n_impossible:
        logger.info(
            "Removing %d row(s) with implied age > %d (reference year %d).",
            n_impossible,
            config.max_plausible_age,
            reference_year,
        )
        df = df.loc[~impossible_mask]

    outlier_mask = df["Income"] > config.income_outlier_cap
    n_outliers = int(outlier_mask.sum())
    if n_outliers:
        logger.info(
            "Removing %d row(s) with Income > %.0f. Dropped rather than "
            "capped: these are isolated extreme outliers (not a systematic "
            "tail), so removing this handful of rows loses negligible "
            "sample while avoiding a fabricated ceiling value in the "
            "clustering feature space.",
            n_outliers,
            config.income_outlier_cap,
        )
        df = df.loc[~outlier_mask]

    n_missing_income = int(df["Income"].isna().sum())
    if n_missing_income:
        if config.income_missing == "impute_median":
            median_income = float(df["Income"].median())
            df = df.assign(Income=df["Income"].fillna(median_income))
            logger.info(
                "Imputed %d missing Income value(s) with the median (%.2f).",
                n_missing_income,
                median_income,
            )
        else:
            df = df.loc[df["Income"].notna()]
            logger.info("Dropped %d row(s) with missing Income.", n_missing_income)

    junk_mask = df["Marital_Status"].isin(JUNK_MARITAL_CATEGORIES)
    n_junk = int(junk_mask.sum())
    if n_junk:
        df["Marital_Status"] = df["Marital_Status"].replace(MARITAL_STATUS_MAP)
        logger.info(
            "Remapped %d row(s) with junk Marital_Status categories %s per "
            "MARITAL_STATUS_MAP (documented in src/data.py).",
            n_junk,
            JUNK_MARITAL_CATEGORIES,
        )

    df = df.reset_index(drop=True)
    n_end = len(df)
    logger.info(
        "Cleaning complete: %d -> %d rows (%d removed, %.1f%% retained).",
        n_start,
        n_end,
        n_start - n_end,
        100 * n_end / n_start,
    )
    return df


def _find_constant_columns(df: pd.DataFrame, candidate_cols: list[str]) -> list[str]:
    """Return which of `candidate_cols` are present and have zero variance."""
    return [
        col
        for col in candidate_cols
        if col in df.columns and df[col].nunique(dropna=False) <= 1
    ]


def _parse_dt_customer(series: pd.Series) -> pd.Series:
    """Parse Dt_Customer strings (dd-mm-yyyy) to datetime64."""
    parsed = pd.to_datetime(series, format=DT_CUSTOMER_FORMAT, errors="coerce")
    n_unparseable = int(parsed.isna().sum() - series.isna().sum())
    if n_unparseable > 0:
        logger.warning(
            "Dt_Customer: %d row(s) failed to parse with format %s and became NaT.",
            n_unparseable,
            DT_CUSTOMER_FORMAT,
        )
    return parsed


def _reference_year(df: pd.DataFrame) -> int:
    """Reference year for age calculations: the latest Dt_Customer on record.

    Chosen over a hard-coded "current year" so age validity tracks whatever
    snapshot of the data is loaded, rather than drifting as real time passes.
    """
    dt_customer = df["Dt_Customer"]
    if not pd.api.types.is_datetime64_any_dtype(dt_customer):
        dt_customer = _parse_dt_customer(dt_customer)
    return int(dt_customer.dt.year.max())
