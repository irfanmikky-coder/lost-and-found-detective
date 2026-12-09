"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed configuration settings for Lost & Found Detective."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="Lost & Found Detective", alias="APP_NAME")
    environment: str = Field(default="development", alias="ENVIRONMENT")
    port: int = Field(default=8080, alias="PORT", ge=1, le=65535)
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    gemini_api_key: str = Field(
        default="", alias="GEMINI_API_KEY", repr=False
    )
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    storage_backend: Literal["memory", "gcp"] = Field(
        default="memory", alias="STORAGE_BACKEND"
    )
    gcp_project_id: str = Field(default="", alias="GCP_PROJECT_ID")
    firestore_database: str = Field(default="(default)", alias="FIRESTORE_DATABASE")
    gcs_bucket_name: str = Field(default="", alias="GCS_BUCKET_NAME")

    match_threshold: float = Field(
        default=0.55, alias="MATCH_THRESHOLD", ge=0.0, le=1.0
    )
    match_window_days: int = Field(default=30, alias="MATCH_WINDOW_DAYS", ge=1, le=365)
    max_upload_bytes: int = Field(
        default=5 * 1024 * 1024, alias="MAX_UPLOAD_BYTES", ge=1024
    )

    rate_limit_per_minute: int = Field(
        default=30, alias="RATE_LIMIT_PER_MINUTE", ge=1
    )
    enable_email_notifications: bool = Field(
        default=False, alias="ENABLE_EMAIL_NOTIFICATIONS"
    )
    seed_demo_data: bool = Field(default=False, alias="SEED_DEMO_DATA")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()

