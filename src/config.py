"""Load, validate, and expose typed settings from config/config.yaml.

Every seed, threshold, and path used downstream must be traceable to this
file rather than hard-coded in src/ — see the "Non-negotiables" section of
the project CLAUDE.md. Validation is collected (not fail-fast) so a single
run surfaces every problem in config/config.yaml at once, rather than
forcing a fix-rerun loop for each field in turn.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config/config.yaml")

_VALID_INCOME_MISSING = {"impute_median", "drop"}
_VALID_SCALERS = {"robust", "standard"}
_VALID_ENCODINGS = {"scaled_pca", "famd"}
_VALID_USE_PCA = {"auto", "true", "false"}
_VALID_CROSS_CHECK = {"agglomerative", "gmm"}
_VALID_MULTIPLE_TESTING = {"holm", "bonferroni"}


class ConfigError(ValueError):
    """Raised when config/config.yaml is missing keys or fails validation."""


@dataclass(frozen=True)
class SeedConfig:
    random_state: int


@dataclass(frozen=True)
class PathsConfig:
    raw: Path
    processed: Path
    figures: Path
    findings: Path


@dataclass(frozen=True)
class CleaningConfig:
    max_plausible_age: int
    income_outlier_cap: float
    income_missing: str
    drop_constant_cols: list[str]


@dataclass(frozen=True)
class FeaturesConfig:
    log_monetary: bool
    scaler: str
    encoding: str
    holdout_cols: list[str]


@dataclass(frozen=True)
class ClusteringConfig:
    k_range: tuple[int, int]
    use_pca: str
    pca_variance_target: float
    kmeans_n_init: int
    cross_check: list[str]
    n_bootstrap: int
    stability_threshold: float


@dataclass(frozen=True)
class ValidationConfig:
    alpha: float
    multiple_testing: str
    min_expected_count: int


@dataclass(frozen=True)
class Config:
    """Typed, immutable view of config/config.yaml."""

    seed: SeedConfig
    paths: PathsConfig
    cleaning: CleaningConfig
    features: FeaturesConfig
    clustering: ClusteringConfig
    validation: ValidationConfig


def configure_logging(level: int = logging.INFO) -> None:
    """Configure root logging so every stage emits structured logs to stdout.

    Call once (e.g. at the top of main.py) before running any pipeline
    stage. Centralized here because config loading is the first thing every
    entry point does.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate config/config.yaml into a typed Config.

    Args:
        path: Path to the YAML config file.

    Returns:
        A validated, immutable Config.

    Raises:
        ConfigError: If the file is missing, malformed, or any field fails
            validation. All validation issues are collected and raised
            together.
    """
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")

    with path.open("r") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ConfigError(f"Config file {path} did not parse to a mapping")

    errors: list[str] = []
    seed = _parse_seed(raw.get("seed", {}), errors)
    paths = _parse_paths(raw.get("paths", {}), errors)
    cleaning = _parse_cleaning(raw.get("cleaning", {}), errors)
    features = _parse_features(raw.get("features", {}), errors)
    clustering = _parse_clustering(raw.get("clustering", {}), errors)
    validation = _parse_validation(raw.get("validation", {}), errors)

    if errors:
        formatted = "\n  - ".join(errors)
        raise ConfigError(f"Invalid {path}:\n  - {formatted}")

    config = Config(
        seed=seed,
        paths=paths,
        cleaning=cleaning,
        features=features,
        clustering=clustering,
        validation=validation,
    )
    logger.info(
        "Loaded config from %s (random_state=%d, k_range=%s)",
        path,
        config.seed.random_state,
        config.clustering.k_range,
    )
    return config


def _require(
    section: dict[str, Any], key: str, section_name: str, errors: list[str]
) -> Any:
    if key not in section:
        errors.append(f"{section_name}.{key} is missing")
        return None
    return section[key]


def _parse_seed(section: dict[str, Any], errors: list[str]) -> SeedConfig:
    random_state = _require(section, "random_state", "seed", errors)
    if random_state is not None and (
        not isinstance(random_state, int) or random_state < 0
    ):
        errors.append("seed.random_state must be a non-negative int")
        random_state = 0
    return SeedConfig(random_state=random_state or 0)


def _parse_paths(section: dict[str, Any], errors: list[str]) -> PathsConfig:
    values: dict[str, Path] = {}
    for key in ("raw", "processed", "figures", "findings"):
        value = _require(section, key, "paths", errors)
        if value is not None and not isinstance(value, str):
            errors.append(f"paths.{key} must be a string")
            value = None
        values[key] = Path(value) if value else Path()
    return PathsConfig(**values)


def _parse_cleaning(section: dict[str, Any], errors: list[str]) -> CleaningConfig:
    max_plausible_age = _require(section, "max_plausible_age", "cleaning", errors)
    if max_plausible_age is not None and (
        not isinstance(max_plausible_age, int) or max_plausible_age <= 0
    ):
        errors.append("cleaning.max_plausible_age must be a positive int")
        max_plausible_age = 100

    income_outlier_cap = _require(section, "income_outlier_cap", "cleaning", errors)
    if income_outlier_cap is not None and (
        not isinstance(income_outlier_cap, (int, float)) or income_outlier_cap <= 0
    ):
        errors.append("cleaning.income_outlier_cap must be a positive number")
        income_outlier_cap = 0.0

    income_missing = _require(section, "income_missing", "cleaning", errors)
    if income_missing is not None and income_missing not in _VALID_INCOME_MISSING:
        errors.append(
            f"cleaning.income_missing must be one of {sorted(_VALID_INCOME_MISSING)}, "
            f"got {income_missing!r}"
        )
        income_missing = "impute_median"

    drop_constant_cols = _require(section, "drop_constant_cols", "cleaning", errors)
    if drop_constant_cols is not None and not _is_str_list(drop_constant_cols):
        errors.append("cleaning.drop_constant_cols must be a list of strings")
        drop_constant_cols = []

    return CleaningConfig(
        max_plausible_age=max_plausible_age or 100,
        income_outlier_cap=float(income_outlier_cap or 0.0),
        income_missing=income_missing or "impute_median",
        drop_constant_cols=list(drop_constant_cols or []),
    )


def _parse_features(section: dict[str, Any], errors: list[str]) -> FeaturesConfig:
    log_monetary = _require(section, "log_monetary", "features", errors)
    if log_monetary is not None and not isinstance(log_monetary, bool):
        errors.append("features.log_monetary must be a bool")
        log_monetary = True

    scaler = _require(section, "scaler", "features", errors)
    if scaler is not None and scaler not in _VALID_SCALERS:
        errors.append(
            f"features.scaler must be one of {sorted(_VALID_SCALERS)}, got {scaler!r}"
        )
        scaler = "robust"

    encoding = _require(section, "encoding", "features", errors)
    if encoding is not None and encoding not in _VALID_ENCODINGS:
        errors.append(
            f"features.encoding must be one of {sorted(_VALID_ENCODINGS)}, got {encoding!r}"
        )
        encoding = "scaled_pca"

    holdout_cols = _require(section, "holdout_cols", "features", errors)
    if holdout_cols is not None and not _is_str_list(holdout_cols):
        errors.append("features.holdout_cols must be a list of strings")
        holdout_cols = []
    if holdout_cols is not None and len(holdout_cols) == 0:
        errors.append(
            "features.holdout_cols must not be empty — response columns must be "
            "named explicitly so the clustering/validation split is enforceable"
        )

    return FeaturesConfig(
        log_monetary=log_monetary if log_monetary is not None else True,
        scaler=scaler or "robust",
        encoding=encoding or "scaled_pca",
        holdout_cols=list(holdout_cols or []),
    )


def _parse_clustering(section: dict[str, Any], errors: list[str]) -> ClusteringConfig:
    k_range_raw = _require(section, "k_range", "clustering", errors)
    k_range = (2, 10)
    if k_range_raw is not None:
        if (
            not isinstance(k_range_raw, list)
            or len(k_range_raw) != 2
            or not all(isinstance(v, int) for v in k_range_raw)
        ):
            errors.append(
                "clustering.k_range must be a 2-element list of ints [low, high]"
            )
        elif k_range_raw[0] < 2 or k_range_raw[1] <= k_range_raw[0]:
            errors.append(
                "clustering.k_range must satisfy 2 <= low < high, " f"got {k_range_raw}"
            )
        else:
            k_range = (k_range_raw[0], k_range_raw[1])

    use_pca_raw = _require(section, "use_pca", "clustering", errors)
    use_pca = "auto"
    if use_pca_raw is not None:
        normalized = str(use_pca_raw).lower()
        if normalized not in _VALID_USE_PCA:
            errors.append(
                f"clustering.use_pca must be one of {sorted(_VALID_USE_PCA)}, "
                f"got {use_pca_raw!r}"
            )
        else:
            use_pca = normalized

    pca_variance_target = _require(section, "pca_variance_target", "clustering", errors)
    if pca_variance_target is not None and (
        not isinstance(pca_variance_target, (int, float))
        or not (0 < pca_variance_target <= 1)
    ):
        errors.append("clustering.pca_variance_target must be in (0, 1]")
        pca_variance_target = 0.9

    kmeans_n_init = _require(section, "kmeans_n_init", "clustering", errors)
    if kmeans_n_init is not None and (
        not isinstance(kmeans_n_init, int) or kmeans_n_init <= 0
    ):
        errors.append("clustering.kmeans_n_init must be a positive int")
        kmeans_n_init = 10

    cross_check = _require(section, "cross_check", "clustering", errors)
    if cross_check is not None:
        if not _is_str_list(cross_check) or not set(cross_check) <= _VALID_CROSS_CHECK:
            errors.append(
                f"clustering.cross_check must be a list drawn from {sorted(_VALID_CROSS_CHECK)}, "
                f"got {cross_check!r}"
            )
            cross_check = []

    n_bootstrap = _require(section, "n_bootstrap", "clustering", errors)
    if n_bootstrap is not None and (
        not isinstance(n_bootstrap, int) or n_bootstrap <= 0
    ):
        errors.append("clustering.n_bootstrap must be a positive int")
        n_bootstrap = 100

    stability_threshold = _require(section, "stability_threshold", "clustering", errors)
    if stability_threshold is not None and (
        not isinstance(stability_threshold, (int, float))
        or not (0 < stability_threshold < 1)
    ):
        errors.append("clustering.stability_threshold must be in (0, 1)")
        stability_threshold = 0.75

    return ClusteringConfig(
        k_range=k_range,
        use_pca=use_pca,
        pca_variance_target=float(pca_variance_target or 0.9),
        kmeans_n_init=kmeans_n_init or 10,
        cross_check=list(cross_check or []),
        n_bootstrap=n_bootstrap or 100,
        stability_threshold=float(stability_threshold or 0.75),
    )


def _parse_validation(section: dict[str, Any], errors: list[str]) -> ValidationConfig:
    alpha = _require(section, "alpha", "validation", errors)
    if alpha is not None and (
        not isinstance(alpha, (int, float)) or not (0 < alpha < 1)
    ):
        errors.append("validation.alpha must be in (0, 1)")
        alpha = 0.05

    multiple_testing = _require(section, "multiple_testing", "validation", errors)
    if multiple_testing is not None and multiple_testing not in _VALID_MULTIPLE_TESTING:
        errors.append(
            f"validation.multiple_testing must be one of {sorted(_VALID_MULTIPLE_TESTING)}, "
            f"got {multiple_testing!r}"
        )
        multiple_testing = "holm"

    min_expected_count = _require(section, "min_expected_count", "validation", errors)
    if min_expected_count is not None and (
        not isinstance(min_expected_count, int) or min_expected_count <= 0
    ):
        errors.append("validation.min_expected_count must be a positive int")
        min_expected_count = 5

    return ValidationConfig(
        alpha=float(alpha or 0.05),
        multiple_testing=multiple_testing or "holm",
        min_expected_count=min_expected_count or 5,
    )


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)
