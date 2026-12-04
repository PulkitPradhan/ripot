"""Typed configuration settings for ripot."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="RIPOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    use_gh_cli: bool = Field(
        default=False,
        description="Explicit opt-in to reuse the GitHub CLI token.",
    )
    github_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("RIPOT_GITHUB_TOKEN", "GITHUB_TOKEN"),
        description="Optional dedicated GitHub API token (never logged or printed).",
    )
    db_path: Path = Field(
        default=Path("data/raw/ripot.sqlite3"),
        description="Path to the SQLite database file.",
    )
    data_dir: Path = Field(
        default=Path("data"),
        description="Root directory for local datasets and manifests.",
    )
    log_level: LogLevel = Field(
        default="INFO",
        description="Application logging level.",
    )
    authorize_training: bool = Field(
        default=False,
        description="Explicit authorization flag required before training runs.",
    )

    @field_validator("github_token", mode="before")
    @classmethod
    def _empty_token_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @property
    def has_github_token(self) -> bool:
        """Return True when a non-empty GitHub token is configured."""
        return self.github_token is not None and bool(self.github_token.get_secret_value().strip())

    @property
    def raw_dir(self) -> Path:
        """Return the directory for raw collected artifacts."""
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """Return the directory for processed datasets."""
        return self.data_dir / "processed"

    @property
    def manifests_dir(self) -> Path:
        """Return the directory for dataset manifests."""
        return self.data_dir / "manifests"


def get_settings() -> Settings:
    """Instantiate and return runtime settings."""
    return Settings()
