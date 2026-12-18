"""ETL pipeline for extracting, cleaning, and loading US stock OHLCV data."""

import argparse
import logging
from datetime import date, timedelta

import pandas as pd
import yfinance as yf
from sqlalchemy import Column, Date, BigInteger, MetaData, Numeric, String, Table
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db import TICKERS, get_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("etl.pipeline")

_metadata = MetaData()
stock_ohlcv_table = Table(
    "stock_ohlcv",
    _metadata,
    Column("ticker", String(10), primary_key=True),
    Column("trade_date", Date, primary_key=True),
    Column("open", Numeric, nullable=False),
    Column("high", Numeric, nullable=False),
    Column("low", Numeric, nullable=False),
    Column("close", Numeric, nullable=False),
    Column("adj_close", Numeric, nullable=False),
    Column("volume", BigInteger, nullable=False),
)


def _flatten_yf_dataframe(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normalize a yfinance DataFrame (single or multi-index) into flat OHLCV columns."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance may return (Price, Ticker) or (Ticker, Price) depending on version/args
        level_0 = df.columns.get_level_values(0)
        level_1 = df.columns.get_level_values(1)
        if ticker in level_0:
            df = df[ticker].copy()
        elif ticker in level_1:
            df = df.xs(ticker, axis=1, level=1).copy()
        else:
            df.columns = [col[0] for col in df.columns]

    df = df.reset_index()
    col_map = {
        "Date": "trade_date",
        "Datetime": "trade_date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adj_close",
        "Volume": "volume",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    if "adj_close" not in df.columns and "close" in df.columns:
        df["adj_close"] = df["close"]

    required = ["trade_date", "open", "high", "low", "close", "adj_close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.warning("Ticker %s missing expected columns %s; skipping.", ticker, missing)
        return pd.DataFrame()

    df = df[required].copy()
    df["ticker"] = ticker
    return df


def extract_ohlcv(
    tickers: list[str],
    mode: str,
    target_date: date | None = None,
) -> pd.DataFrame:
    """Extract OHLCV data from yfinance for backfill or daily mode."""
    frames: list[pd.DataFrame] = []

    if mode == "backfill":
        logger.info("Downloading 5-year historical OHLCV for %s", tickers)
        raw = yf.download(
            tickers=tickers,
            period="5y",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
    else:
        ref_date = target_date or date.today()
        start_date = ref_date - timedelta(days=10)
        end_date = ref_date + timedelta(days=1)
        logger.info(
            "Downloading daily window (%s to %s) for %s",
            start_date.isoformat(),
            end_date.isoformat(),
            tickers,
        )
        raw = yf.download(
            tickers=tickers,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            progress=False,
            threads=False,
        )

    if raw is None or raw.empty:
        return pd.DataFrame()

    for ticker in tickers:
        if len(tickers) == 1 and not isinstance(raw.columns, pd.MultiIndex):
            df_t = _flatten_yf_dataframe(raw, ticker)
        else:
            df_t = _flatten_yf_dataframe(raw, ticker)
        if not df_t.empty:
            frames.append(df_t)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def transform_ohlcv(
    df: pd.DataFrame,
    mode: str,
    target_date: date | None = None,
) -> pd.DataFrame:
    """Clean, standardize dtypes, deduplicate, and filter daily target rows."""
    if df.empty:
        return df

    cleaned = df.copy()
    cleaned["trade_date"] = pd.to_datetime(cleaned["trade_date"], errors="coerce").dt.date

    numeric_cols = ["open", "high", "low", "close", "adj_close", "volume"]
    for col in numeric_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna(subset=["ticker", "trade_date", "close", "volume", "open", "high", "low", "adj_close"])
    cleaned = cleaned[cleaned["volume"] >= 0].copy()
    cleaned["volume"] = cleaned["volume"].astype("int64")

    cleaned = cleaned.sort_values(["ticker", "trade_date"]).drop_duplicates(
        subset=["ticker", "trade_date"],
        keep="last",
    )

    if mode == "daily":
        if target_date is not None:
            cleaned = cleaned[cleaned["trade_date"] == target_date].copy()
        else:
            latest_date = cleaned["trade_date"].max()
            logger.info("No --target-date provided; using latest completed trading day: %s", latest_date)
            cleaned = cleaned[cleaned["trade_date"] == latest_date].copy()

    return cleaned.reset_index(drop=True)


def upsert_ohlcv(df: pd.DataFrame, chunk_size: int = 1000) -> int:
    """Idempotently upsert cleaned OHLCV rows into PostgreSQL."""
    if df.empty:
        logger.warning("No OHLCV rows to upsert.")
        return 0

    records = df[
        ["ticker", "trade_date", "open", "high", "low", "close", "adj_close", "volume"]
    ].to_dict(orient="records")

    engine = get_engine()
    total = 0
    with engine.begin() as conn:
        for i in range(0, len(records), chunk_size):
            batch = records[i : i + chunk_size]
            stmt = pg_insert(stock_ohlcv_table).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["ticker", "trade_date"],
                set_={
                    "open": stmt.excluded.open,
                    "high": stmt.excluded.high,
                    "low": stmt.excluded.low,
                    "close": stmt.excluded.close,
                    "adj_close": stmt.excluded.adj_close,
                    "volume": stmt.excluded.volume,
                },
            )
            conn.execute(stmt)
            total += len(batch)

    logger.info("Upserted %d rows into stock_ohlcv.", total)
    return total


def run_pipeline(
    mode: str = "daily",
    target_date: date | None = None,
    skip_features: bool = False,
) -> int:
    """Execute Extract -> Transform -> Load (plus daily 100-day indicator refresh)."""
    raw_df = extract_ohlcv(TICKERS, mode=mode, target_date=target_date)
    clean_df = transform_ohlcv(raw_df, mode=mode, target_date=target_date)
    upserted = upsert_ohlcv(clean_df)
    if upserted > 0 and mode == "daily" and not skip_features:
        from src.features.engineer import run_feature_engineering

        ind_rows = run_feature_engineering(mode="daily", target_date=target_date)
        logger.info("Refreshed %d daily indicator rows in stock_indicators.", ind_rows)
    return upserted


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stock OHLCV ETL Pipeline")
    parser.add_argument(
        "--mode",
        choices=["backfill", "daily"],
        default="daily",
        help="Execution mode: 5-year historical backfill or daily batch (default: daily).",
    )
    parser.add_argument(
        "--target-date",
        type=date.fromisoformat,
        default=None,
        help="Optional target trading date (YYYY-MM-DD) for --mode daily.",
    )
    parser.add_argument(
        "--skip-features",
        action="store_true",
        help="Skip refreshing stock_indicators after a daily OHLCV load.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    import os
    from sqlalchemy import text

    args = parse_args(argv)
    run_id_env = (os.getenv("PIPELINE_RUN_ID") or "").strip()
    precreated_run_id = int(run_id_env) if run_id_env.isdigit() else None

    try:
        upserted = run_pipeline(
            mode=args.mode,
            target_date=args.target_date,
            skip_features=args.skip_features,
        )
        if precreated_run_id is not None:
            engine = get_engine()
            try:
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            """
                            UPDATE pipeline_runs
                            SET status = 'success',
                                finished_at = (NOW() AT TIME ZONE 'UTC'),
                                records_affected = :records,
                                summary_message = :summary
                            WHERE id = :run_id
                            """
                        ),
                        {
                            "records": int(upserted),
                            "summary": (
                                f"ETL ({args.mode}) succeeded: upserted {upserted} OHLCV row(s)"
                                + ("" if args.skip_features else " and refreshed daily technical indicators.")
                            ),
                            "run_id": precreated_run_id,
                        },
                    )
            finally:
                engine.dispose()
    except Exception as exc:
        if precreated_run_id is not None:
            engine = get_engine()
            try:
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            """
                            UPDATE pipeline_runs
                            SET status = 'failed',
                                finished_at = (NOW() AT TIME ZONE 'UTC'),
                                summary_message = :summary
                            WHERE id = :run_id
                            """
                        ),
                        {
                            "summary": f"ETL ({args.mode}) failed: {type(exc).__name__}: {exc}"[:1000],
                            "run_id": precreated_run_id,
                        },
                    )
            finally:
                engine.dispose()
        raise


if __name__ == "__main__":
    main()
