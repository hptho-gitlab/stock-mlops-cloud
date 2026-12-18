"""Database session management enforcing the least-privilege `fastapi_web` PostgreSQL role."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.db import get_database_url

# All FastAPI request handlers connect strictly using `role="web"` (`fastapi_web`):
# - SELECT-only on: tickers, stock_ohlcv, stock_indicators, model_predictions,
#                   model_metrics, aiops_telemetry, pipeline_runs
# - SELECT/INSERT/UPDATE/DELETE only on: users, user_watchlist, saved_forecasts
web_engine: Engine = create_engine(
    get_database_url(role="web"),
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=5,
    pool_recycle=1800,
)

SessionLocal = sessionmaker(
    bind=web_engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a least-privilege `fastapi_web` SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()
