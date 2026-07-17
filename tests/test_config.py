"""Tests for src/config.py: loading and validating config/config.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import ConfigError, load_config

PROJECT_CONFIG = Path("config/config.yaml")


def _write_config(tmp_path: Path, overrides: dict) -> Path:
    """Write a valid base config to tmp_path, deep-merging in overrides."""
    base = yaml.safe_load(PROJECT_CONFIG.read_text())
    for section, values in overrides.items():
        base.setdefault(section, {}).update(values)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(base))
    return config_path


def test_loads_project_config() -> None:
    """The real config/config.yaml in this repo must load and validate cleanly."""
    config = load_config(PROJECT_CONFIG)
    assert config.seed.random_state == 42
    assert config.clustering.k_range == (2, 10)
    assert "Response" in config.features.holdout_cols


def test_missing_file_raises() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config("config/does_not_exist.yaml")


def test_invalid_scaler_raises(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, {"features": {"scaler": "minmax"}})
    with pytest.raises(ConfigError, match="scaler"):
        load_config(config_path)


def test_empty_holdout_cols_raises(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, {"features": {"holdout_cols": []}})
    with pytest.raises(ConfigError, match="holdout_cols"):
        load_config(config_path)


def test_invalid_k_range_raises(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, {"clustering": {"k_range": [10, 2]}})
    with pytest.raises(ConfigError, match="k_range"):
        load_config(config_path)


def test_alpha_out_of_range_raises(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, {"validation": {"alpha": 1.5}})
    with pytest.raises(ConfigError, match="alpha"):
        load_config(config_path)


def test_use_pca_accepts_bool_and_string(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, {"clustering": {"use_pca": True}})
    config = load_config(config_path)
    assert config.clustering.use_pca == "true"


def test_multiple_errors_collected_together(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "features": {"scaler": "bogus"},
            "validation": {"alpha": -1},
        },
    )
    with pytest.raises(ConfigError) as exc_info:
        load_config(config_path)
    message = str(exc_info.value)
    assert "scaler" in message
    assert "alpha" in message
