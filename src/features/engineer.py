"""Feature engineering module for computing technical indicators from OHLCV data."""

import argparse
import logging
from datetime import date

import numpy as np
import pandas as pd
from sqlalchemy import Column, Date, MetaData, Numeric, String, Table, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from src.db import TICKERS, get_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("features.engineer")

LOOKBACK_TRADING_DAYS = 100

INDICATOR_COLS = [
    "sma_20",
    "ema_12",
    "ema_26",
    "rsi_14",
    "macd",
    "macd_signal",
    "bb_upper",
    "bb_lower",
    "return_1d",
    "return_5d",
    "volume_change",
]

_metadata = MetaData()
stock_indicators_table = Table(
    "stock_indicators",
    _metadata,
    Column("ticker", String(10), primary_key=True),
    Column("trade_date", Date, primary_key=True),
    Column("sma_20", Numeric, nullable=False),
    Column("ema_12", Numeric, nullable=False),
    Column("ema_26", Numeric, nullable=False),
    Column("rsi_14", Numeric, nullable=False),
    Column("macd", Numeric, nullable=False),
    Column("macd_signal", Numeric, nullable=False),
    Column("bb_upper", Numeric, nullable=False),
    Column("bb_lower", Numeric, nullable=False),
    Column("return_1d", Numeric, nullable=False),
    Column("return_5d", Numeric, nullable=False),
    Column("volume_change", Numeric, nullable=False),
)


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute Wilder's RSI(14) without NaNs after the warm-up period."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Handle zero-loss (all gains -> 100) and flat (0/0 -> 50) after warm-up
    warm_mask = avg_gain.notna() & avg_loss.notna()
    rsi = rsi.where(~(warm_mask & (avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    rsi = rsi.where(~(warm_mask & (avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def compute_indicators_for_ticker(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all technical indicators for a single ticker's ascending OHLCV DataFrame."""
    out = df.sort_values("trade_date").reset_index(drop=True).copy()
    close = out["close"].astype(float)
    volume = out["volume"].astype(float)

    out["sma_20"] = close.rolling(window=20, min_periods=20).mean()
    out["ema_12"] = close.ewm(span=12, adjust=False, min_periods=12).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["rsi_14"] = compute_rsi(close, period=14)

    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False, min_periods=9).mean()

    std_20 = close.rolling(window=20, min_periods=20).std(ddof=0)
    out["bb_upper"] = out["sma_20"] + 2.0 * std_20
    out["bb_lower"] = out["sma_20"] - 2.0 * std_20

    out["return_1d"] = close.pct_change(periods=1)
    out["return_5d"] = close.pct_change(periods=5)
    out["volume_change"] = volume.pct_change(periods=1).replace([np.inf, -np.inf], 0.0)

    return out[["ticker", "trade_date", *INDICATOR_COLS]]


def _resolve_target_date(engine, target_date: date | None) -> date | None:
    """Resolve the target trading date, defaulting to the latest trade_date in stock_ohlcv."""
    if target_date is not None:
        return target_date
    with engine.connect() as conn:
        latest = conn.execute(text("SELECT MAX(trade_date) FROM stock_ohlcv")).scalar()
    return latest


def _fetch_ohlcv_for_ticker(engine, ticker: str, mode: str, target_date: date | None) -> pd.DataFrame:
    """Fetch full history (backfill) or trailing 100 trading days (daily) from stock_ohlcv."""
    if mode == "backfill":
        query = text(
            """
            SELECT ticker, trade_date, close, volume
            FROM stock_ohlcv
            WHERE ticker = :ticker
            ORDER BY trade_date ASC
            """
        )
        params = {"ticker": ticker}
    else:
        query = text(
            """
            SELECT ticker, trade_date, close, volume
            FROM (
                SELECT ticker, trade_date, close, volume
                FROM stock_ohlcv
                WHERE ticker = :ticker AND trade_date <= :target_date
                ORDER BY trade_date DESC
                LIMIT :limit
            ) sub
            ORDER BY trade_date ASC
            """
        )
        params = {
            "ticker": ticker,
            "target_date": target_date,
            "limit": LOOKBACK_TRADING_DAYS,
        }

    with engine.connect() as conn:
        return pd.read_sql(query, conn, params=params)


def upsert_indicators(engine, df: pd.DataFrame, chunk_size: int = 1000) -> int:
    """Idempotently upsert engineered indicators into stock_indicators."""
    if df.empty:
        logger.warning("No indicator rows to upsert.")
        return 0

    records = df[["ticker", "trade_date", *INDICATOR_COLS]].to_dict(orient="records")
    total = 0
    with engine.begin() as conn:
        for i in range(0, len(records), chunk_size):
            batch = records[i : i + chunk_size]
            stmt = pg_insert(stock_indicators_table).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=["ticker", "trade_date"],
                set_={col: getattr(stmt.excluded, col) for col in INDICATOR_COLS},
            )
            conn.execute(stmt)
            total += len(batch)

    logger.info("Upserted %d rows into stock_indicators.", total)
    return total


def run_feature_engineering(mode: str, target_date: date | None = None) -> int:
    """Compute and persist technical indicators for all tickers."""
    engine = get_engine()
    resolved_date = _resolve_target_date(engine, target_date) if mode == "daily" else None
    if mode == "daily" and resolved_date is None:
        logger.warning("stock_ohlcv is empty; cannot run daily feature engineering.")
        return 0

    frames: list[pd.DataFrame] = []
    for ticker in TICKERS:
        ohlcv_df = _fetch_ohlcv_for_ticker(engine, ticker, mode=mode, target_date=resolved_date)
        if ohlcv_df.empty:
            logger.warning("No OHLCV data found for %s.", ticker)
            continue

        ind_df = compute_indicators_for_ticker(ohlcv_df)
        if mode == "daily":
            ind_df = ind_df[ind_df["trade_date"] == resolved_date].copy()
            ind_df = ind_df.dropna(subset=INDICATOR_COLS)
            if ind_df.empty:
                logger.warning(
                    "No valid indicator row for %s on %s (insufficient history or non-trading day).",
                    ticker,
                    resolved_date,
                )
        else:
            ind_df = ind_df.dropna(subset=INDICATOR_COLS).copy()

        if not ind_df.empty:
            frames.append(ind_df)

    if not frames:
        return 0

    all_indicators = pd.concat(frames, ignore_index=True)
    return upsert_indicators(engine, all_indicators)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stock Technical Indicator Feature Engineering")
    parser.add_argument(
        "--mode",
        choices=["backfill", "daily"],
        default="daily",
        help="Execution mode: full history backfill or daily target_date with 100-day lookback (default: daily).",
    )
    parser.add_argument(
        "--target-date",
        type=date.fromisoformat,
        default=None,
        help="Optional target trading date (YYYY-MM-DD) for --mode daily.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_feature_engineering(mode=args.mode, target_date=args.target_date)


if __name__ == "__main__":
    main()
