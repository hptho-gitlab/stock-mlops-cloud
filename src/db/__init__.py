"""Shared database and configuration utilities (Tier 1 & Tier 2 PostgreSQL)."""

from __future__ import annotations

import os
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

load_dotenv()

TICKERS: list[str] = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]


def _resolve_host_port_db() -> tuple[str, str, str, bool]:
    """Resolve (host, port, db, using_remote_db) from DB_* or POSTGRES_* env vars."""
    remote_host = (os.getenv("DB_HOST") or "").strip()
    if remote_host:
        port = (os.getenv("DB_PORT") or os.getenv("POSTGRES_PORT") or "5432").strip()
        db = (os.getenv("DB_NAME") or os.getenv("POSTGRES_DB") or "stock_mlops").strip()
        return remote_host, port, db, True

    host = os.getenv("POSTGRES_HOST", "localhost")
    port = os.getenv("POSTGRES_PORT", "5432")
    db = os.getenv("POSTGRES_DB", "stock_mlops")
    return host, port, db, False


def get_database_url(read_only: bool = False, role: str | None = None) -> str:
    """Build the PostgreSQL SQLAlchemy connection URL from environment variables.

    Parameters
    ----------
    read_only:
        Legacy flag preserved for existing test compatibility.
    role:
        Optional explicit v4 role selector:
        * ``"web"`` -> least-privilege ``WEB_DB_USER`` / ``WEB_DB_PASSWORD`` (``fastapi_web``)
        * ``"pipeline"`` -> worker ``PIPELINE_DB_USER`` (if set) or primary worker DB user
        * ``"admin"`` / ``None`` -> primary owner/worker DB credentials
    """
    host, port, db, using_remote_db = _resolve_host_port_db()

    if role == "web":
        user = (os.getenv("WEB_DB_USER") or "fastapi_web").strip()
        password = os.getenv("WEB_DB_PASSWORD") or "fastapi_web_pass"
    elif read_only:
        user = os.getenv("STREAMLIT_DB_USER", "streamlit_ro")
        password = os.getenv("STREAMLIT_DB_PASSWORD", "streamlit_ro_pass")
    elif role == "pipeline" and (os.getenv("PIPELINE_DB_USER") or "").strip():
        user = os.getenv("PIPELINE_DB_USER", "pipeline_rw").strip()
        password = os.getenv("PIPELINE_DB_PASSWORD") or "pipeline_rw_pass"
    elif using_remote_db:
        user = (os.getenv("DB_USER") or os.getenv("POSTGRES_USER") or "postgres").strip()
        password = os.getenv("DB_PASSWORD") or os.getenv("POSTGRES_PASSWORD", "postgres_local_pass")
    else:
        user = os.getenv("POSTGRES_USER", "postgres")
        password = os.getenv("POSTGRES_PASSWORD", "postgres_local_pass")

    # Quote credentials only if they contain URL-reserved characters (@, :, /, etc.)
    safe_user = quote_plus(user) if any(ch in user for ch in "@:/?#%") else user
    safe_pass = quote_plus(password) if any(ch in password for ch in "@:/?#%") else password
    return f"postgresql+psycopg2://{safe_user}:{safe_pass}@{host}:{port}/{db}"


def get_engine(read_only: bool = False, role: str | None = None) -> Engine:
    """Create a SQLAlchemy Engine for PostgreSQL."""
    return create_engine(get_database_url(read_only=read_only, role=role), pool_pre_ping=True)
