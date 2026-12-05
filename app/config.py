"""Validated application configuration."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    tavily_api_key: SecretStr | None = None
    research_year: int = Field(default=2027, ge=2020, le=2100)
    research_window_days: int = Field(default=60, ge=1, le=365)
    research_as_of: date = Field(default_factory=date.today)
    output_dir: Path = Path("data/output")
    request_timeout_seconds: float = Field(default=15.0, gt=0, le=120)
    max_page_bytes: int = Field(default=1_000_000, ge=1024, le=10_000_000)
    max_search_results: int = Field(default=8, ge=1, le=20)
    max_retries: int = Field(default=3, ge=0, le=8)
    retry_backoff_seconds: float = Field(default=0.5, ge=0, le=30)

    @field_validator("gemini_model")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized or any(char.isspace() for char in normalized):
            raise ValueError("GEMINI_MODEL must be a non-empty model identifier")
        return normalized

    @field_validator("output_dir")
    @classmethod
    def validate_output_dir(cls, value: Path) -> Path:
        if value.is_absolute() or ".." in value.parts:
            raise ValueError("OUTPUT_DIR must be a safe relative path")
        return value


def get_settings() -> Settings:
    """Return a fresh validated settings object."""
    return Settings()
