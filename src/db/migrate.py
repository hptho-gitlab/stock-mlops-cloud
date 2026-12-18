"""Idempotent v4 PostgreSQL schema migration, role enforcement, and bcrypt user seeding.

Usage:
    python -m src.db.migrate
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import bcrypt
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.db import get_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("db.migrate")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MIGRATION_SQL = PROJECT_ROOT / "sql" / "02_v4_migration.sql"

DEFAULT_WATCHLIST_TICKERS: tuple[str, ...] = ("AAPL", "NVDA", "MSFT")


def hash_password(plain_password: str) -> str:
    """Generate a salted bcrypt password hash (UTF-8 string)."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain_password.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Check whether plain_password matches an existing bcrypt hash."""
    try:
        return bcrypt.checkpw(
            plain_password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except ValueError:
        return False


def execute_sql_file(engine: Engine, sql_path: Path = DEFAULT_MIGRATION_SQL) -> None:
    """Execute the full idempotent migration SQL file atomically via psycopg2."""
    if not sql_path.is_file():
        raise FileNotFoundError(f"Migration SQL file not found: {sql_path}")

    sql_script = sql_path.read_text(encoding="utf-8")
    raw_conn = engine.raw_connection()
    try:
        with raw_conn.cursor() as cur:
            cur.execute(sql_script)
        raw_conn.commit()
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()
    logger.info("Applied SQL migration cleanly: %s", sql_path.name)


def sync_role_credentials(engine: Engine) -> None:
    """Synchronize fastapi_web and pipeline_rw role passwords with .env configuration."""
    web_user = (os.getenv("WEB_DB_USER") or "fastapi_web").strip()
    web_password = os.getenv("WEB_DB_PASSWORD") or "fastapi_web_pass"

    pipeline_user = (os.getenv("PIPELINE_DB_USER") or "pipeline_rw").strip()
    pipeline_password = os.getenv("PIPELINE_DB_PASSWORD") or "pipeline_rw_pass"

    sync_sql = text(
        """
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :web_user) THEN
                EXECUTE format('CREATE ROLE %I WITH LOGIN PASSWORD %L', :web_user, :web_pw);
            ELSE
                EXECUTE format('ALTER ROLE %I WITH LOGIN PASSWORD %L', :web_user, :web_pw);
            END IF;

            IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :pipe_user) THEN
                EXECUTE format('CREATE ROLE %I WITH LOGIN PASSWORD %L', :pipe_user, :pipe_pw);
            ELSE
                EXECUTE format('ALTER ROLE %I WITH LOGIN PASSWORD %L', :pipe_user, :pipe_pw);
            END IF;

            EXECUTE format('GRANT CONNECT ON DATABASE %I TO %I', current_database(), :web_user);
            EXECUTE format('GRANT CONNECT ON DATABASE %I TO %I', current_database(), :pipe_user);
            EXECUTE format('GRANT USAGE ON SCHEMA public TO %I, %I', :web_user, :pipe_user);

            IF :web_user <> 'fastapi_web' THEN
                EXECUTE format('GRANT fastapi_web TO %I', :web_user);
            END IF;
            IF :pipe_user <> 'pipeline_rw' THEN
                EXECUTE format('GRANT pipeline_rw TO %I', :pipe_user);
            END IF;
        END
        $$;
        """
    )
    with engine.begin() as conn:
        conn.execute(
            sync_sql,
            {
                "web_user": web_user,
                "web_pw": web_password,
                "pipe_user": pipeline_user,
                "pipe_pw": pipeline_password,
            },
        )
    logger.info("Verified least-privilege PostgreSQL roles: %s (web), %s (worker).", web_user, pipeline_user)


def _upsert_demo_user(
    conn,
    email: str,
    plain_password: str,
    full_name: str,
    role: str,
) -> int:
    """Idempotently create or synchronize a demo user account with a bcrypt hash."""
    existing = conn.execute(
        text("SELECT id, password_hash, role FROM users WHERE email = :email"),
        {"email": email},
    ).mappings().first()

    if existing is None:
        pw_hash = hash_password(plain_password)
        user_id = conn.execute(
            text(
                """
                INSERT INTO users (email, password_hash, full_name, role, is_locked)
                VALUES (:email, :password_hash, :full_name, :role, FALSE)
                RETURNING id
                """
            ),
            {
                "email": email,
                "password_hash": pw_hash,
                "full_name": full_name,
                "role": role,
            },
        ).scalar_one()
        logger.info("Seeded account %s (role=%s, id=%d).", email, role, user_id)
        return int(user_id)

    user_id = int(existing["id"])
    needs_pw_update = not verify_password(plain_password, str(existing["password_hash"]))
    needs_role_update = existing["role"] != role
    if needs_pw_update or needs_role_update:
        new_hash = hash_password(plain_password) if needs_pw_update else existing["password_hash"]
        conn.execute(
            text(
                """
                UPDATE users
                SET password_hash = :password_hash,
                    role = :role
                WHERE id = :id
                """
            ),
            {"password_hash": new_hash, "role": role, "id": user_id},
        )
        logger.info("Synchronized existing account %s (role=%s, id=%d).", email, role, user_id)
    else:
        logger.info("Account %s (role=%s, id=%d) already up-to-date.", email, role, user_id)
    return user_id


def seed_demo_accounts_and_watchlist(engine: Engine) -> dict[str, int]:
    """Idempotently seed Admin + Demo User accounts (bcrypt) and 3 default watchlist tickers."""
    admin_email = (os.getenv("DEMO_ADMIN_EMAIL") or "admin@stockmlops.local").strip().lower()
    admin_password = os.getenv("DEMO_ADMIN_PASSWORD") or "Admin@123456"
    admin_name = (os.getenv("DEMO_ADMIN_NAME") or "Quản trị viên Hệ thống").strip()

    user_email = (os.getenv("DEMO_USER_EMAIL") or "demo@stockmlops.local").strip().lower()
    user_password = os.getenv("DEMO_USER_PASSWORD") or "User@123456"
    user_name = (os.getenv("DEMO_USER_NAME") or "Nhà đầu tư Demo").strip()

    seeded_watchlist = 0
    with engine.begin() as conn:
        admin_id = _upsert_demo_user(conn, admin_email, admin_password, admin_name, role="admin")
        demo_user_id = _upsert_demo_user(conn, user_email, user_password, user_name, role="user")

        existing_wl_count = int(
            conn.execute(
                text("SELECT COUNT(*) FROM user_watchlist WHERE user_id = :uid"),
                {"uid": demo_user_id},
            ).scalar_one()
        )
        if existing_wl_count == 0:
            for ticker in DEFAULT_WATCHLIST_TICKERS:
                res = conn.execute(
                    text(
                        """
                        INSERT INTO user_watchlist (user_id, ticker)
                        VALUES (:uid, :ticker)
                        ON CONFLICT (user_id, ticker) DO NOTHING
                        """
                    ),
                    {"uid": demo_user_id, "ticker": ticker},
                )
                seeded_watchlist += int(res.rowcount or 0)
            logger.info(
                "Seeded %d default watchlist tickers %s for %s.",
                seeded_watchlist,
                list(DEFAULT_WATCHLIST_TICKERS),
                user_email,
            )
        else:
            logger.info(
                "Watchlist for %s already contains %d ticker(s); left unchanged.",
                user_email,
                existing_wl_count,
            )

    return {
        "admin_id": admin_id,
        "demo_user_id": demo_user_id,
        "watchlist_seeded": seeded_watchlist,
    }


def run_migration(engine: Engine | None = None, sql_path: Path = DEFAULT_MIGRATION_SQL) -> dict[str, int]:
    """Run full v4 database schema migration, least-privilege role setup, and demo seeding."""
    own_engine = engine is None
    db_engine = engine or get_engine()
    try:
        execute_sql_file(db_engine, sql_path=sql_path)
        sync_role_credentials(db_engine)
        seed_info = seed_demo_accounts_and_watchlist(db_engine)

        summary_tables = (
            "tickers",
            "stock_ohlcv",
            "stock_indicators",
            "model_predictions",
            "model_metrics",
            "users",
            "user_watchlist",
            "saved_forecasts",
            "aiops_telemetry",
            "pipeline_runs",
        )
        counts: dict[str, int] = {}
        with db_engine.connect() as conn:
            for tbl in summary_tables:
                counts[tbl] = int(conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar_one())

        logger.info("Migration verification counts: %s", counts)
        return {**counts, **seed_info}
    finally:
        if own_engine:
            db_engine.dispose()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Idempotent v4 PostgreSQL schema migration & least-privilege setup"
    )
    parser.add_argument(
        "--sql-path",
        type=Path,
        default=DEFAULT_MIGRATION_SQL,
        help=f"Path to migration SQL script (default: {DEFAULT_MIGRATION_SQL}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_migration(sql_path=args.sql_path)


if __name__ == "__main__":
    main()
