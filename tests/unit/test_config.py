"""Unit tests for `ripot.config` and training guardrails."""

from __future__ import annotations

from pathlib import Path

import pytest

from ripot.cli.doctor import PowerStatus
from ripot.config import Settings, get_settings
from training.train import TrainingGuardError, ensure_training_allowed


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify default configuration values when env vars are unset."""
    monkeypatch.chdir(tmp_path)
    for var in (
        "GITHUB_TOKEN",
        "RIPOT_GITHUB_TOKEN",
        "RIPOT_DB_PATH",
        "RIPOT_DATA_DIR",
        "RIPOT_LOG_LEVEL",
        "RIPOT_AUTHORIZE_TRAINING",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = get_settings()

    assert settings.github_token is None
    assert settings.has_github_token is False
    assert settings.db_path == Path("data/raw/ripot.sqlite3")
    assert settings.data_dir == Path("data")
    assert settings.raw_dir == Path("data/raw")
    assert settings.processed_dir == Path("data/processed")
    assert settings.manifests_dir == Path("data/manifests")
    assert settings.log_level == "INFO"
    assert settings.authorize_training is False


def test_settings_env_overrides_and_secret_masking(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify env parsing, log-level normalization, and empty token handling."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_TOKEN", "   ")
    settings_empty = Settings()
    assert settings_empty.github_token is None
    assert settings_empty.has_github_token is False

    secret_value = "ghp_example_secret_token_12345"
    monkeypatch.setenv("GITHUB_TOKEN", secret_value)
    monkeypatch.setenv("RIPOT_LOG_LEVEL", "debug")
    monkeypatch.setenv("RIPOT_AUTHORIZE_TRAINING", "true")
    monkeypatch.setenv("RIPOT_DATA_DIR", "custom_data")

    settings = Settings()
    assert settings.has_github_token is True
    assert settings.log_level == "DEBUG"
    assert settings.authorize_training is True
    assert settings.raw_dir == Path("custom_data/raw")
    assert secret_value not in repr(settings)


def test_training_guard_blocks_without_auth_and_ac_power() -> None:
    """Training guard must require both explicit authorization and AC power."""
    unauthorized = Settings(authorize_training=False)
    ac_on = PowerStatus(on_ac_power=True)
    ac_off = PowerStatus(on_ac_power=False)
    ac_unknown = PowerStatus(on_ac_power=None)

    with pytest.raises(TrainingGuardError, match="RIPOT_AUTHORIZE_TRAINING"):
        ensure_training_allowed(settings=unauthorized, power_status=ac_on)

    authorized = Settings(authorize_training=True)
    with pytest.raises(TrainingGuardError, match="AC power"):
        ensure_training_allowed(settings=authorized, power_status=ac_off)

    with pytest.raises(TrainingGuardError, match="AC power"):
        ensure_training_allowed(settings=authorized, power_status=ac_unknown)

    ensure_training_allowed(settings=authorized, power_status=ac_on)


def test_dedicated_token_takes_precedence_over_compatibility_alias(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RIPOT_GITHUB_TOKEN", "dedicated-test-token")
    monkeypatch.setenv("GITHUB_TOKEN", "compatibility-test-token")
    monkeypatch.setenv("RIPOT_USE_GH_CLI", "true")
    settings = Settings()
    assert settings.github_token is not None
    assert settings.github_token.get_secret_value() == "dedicated-test-token"
    assert settings.use_gh_cli is True
