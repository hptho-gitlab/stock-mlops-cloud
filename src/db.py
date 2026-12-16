"""Shared database and configuration utilities."""

import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

load_dotenv()

TICKERS: list[str] = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]


def get_database_url(read_only: bool = False) -> str:
    """Build the PostgreSQL SQLAlchemy connection URL from environment variables.

    Supports both Local Tier 1 ``POSTGRES_*`` variables and Tier 2 AWS RDS
    ``DB_*`` variables (``DB_HOST``, ``DB_PORT``, ``DB_NAME``, ``DB_USER``,
    ``DB_PASSWORD``) when ``DB_HOST`` is configured.
    """
    rds_host = (os.getenv("DB_HOST") or "").strip()
    if rds_host:
        host = rds_host
        port = (os.getenv("DB_PORT") or os.getenv("POSTGRES_PORT") or "5432").strip()
        db = (os.getenv("DB_NAME") or os.getenv("POSTGRES_DB") or "stock_mlops").strip()
    else:
        host = os.getenv("POSTGRES_HOST", "localhost")
        port = os.getenv("POSTGRES_PORT", "5432")
        db = os.getenv("POSTGRES_DB", "stock_mlops")

    if read_only:
        user = os.getenv("STREAMLIT_DB_USER", "streamlit_ro")
        password = os.getenv("STREAMLIT_DB_PASSWORD", "streamlit_ro_pass")
    elif rds_host:
        user = (os.getenv("DB_USER") or os.getenv("POSTGRES_USER") or "postgres").strip()
        password = os.getenv("DB_PASSWORD") or os.getenv("POSTGRES_PASSWORD", "postgres_local_pass")
    else:
        user = os.getenv("POSTGRES_USER", "postgres")
        password = os.getenv("POSTGRES_PASSWORD", "postgres_local_pass")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


def get_engine(read_only: bool = False) -> Engine:
    """Create a SQLAlchemy Engine for PostgreSQL."""
    return create_engine(get_database_url(read_only=read_only), pool_pre_ping=True)
