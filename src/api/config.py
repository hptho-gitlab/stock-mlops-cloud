"""Environment configuration for the v4 FastAPI REST backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    configured = [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]
    defaults = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ]
    merged: list[str] = []
    for item in [*defaults, *configured]:
        if item not in merged:
            merged.append(item)
    return merged


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    app_title: str = "Stock MLOps & AIOps Cloud API"
    app_version: str = "4.0.0"

    # JWT Authentication (HS256, 24h = 1440 minutes default)
    jwt_secret_key: str = field(
        default_factory=lambda: os.getenv(
            "JWT_SECRET_KEY",
            "dev_fallback_secret_change_in_production_64_chars_minimum_key_00",
        )
    )
    jwt_algorithm: str = field(default_factory=lambda: os.getenv("JWT_ALGORITHM", "HS256"))
    jwt_expire_minutes: int = field(
        default_factory=lambda: int(os.getenv("JWT_ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
    )

    # CORS Origins (Vite dev server + configurable domains)
    cors_origins: list[str] = field(default_factory=_parse_cors_origins)

    # Pinned Model Version
    default_model_version: str = field(default_factory=lambda: os.getenv("MODEL_VERSION", "v1"))

    # Least-privilege PostgreSQL role names
    web_db_user: str = field(
        default_factory=lambda: (os.getenv("WEB_DB_USER") or "fastapi_web").strip()
    )
    pipeline_db_user: str = field(
        default_factory=lambda: (os.getenv("PIPELINE_DB_USER") or "pipeline_rw").strip()
    )
    pipeline_db_password: str = field(
        default_factory=lambda: os.getenv("PIPELINE_DB_PASSWORD") or "pipeline_rw_pass"
    )


def get_settings() -> Settings:
    """Return fresh settings reflecting current environment variables."""
    return Settings()


settings = get_settings()
