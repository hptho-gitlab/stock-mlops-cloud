"""Lightweight production batch inference (XGBoost via joblib + LSTM via onnxruntime).

EC2 memory discipline (Overview v3, Section 3.4 #4 / #7):
    * NO ``torch`` / ``tensorflow`` imports anywhere in this module.
    * The LSTM is executed through ``onnxruntime.InferenceSession``.
    * XGBoost and the TRAIN-fitted feature scaler are loaded with ``joblib``.
    * Feature vectors are built by the shared torch-free helper
      ``src.features.model_features`` (identical to offline training).

Modes
-----
``--mode backfill --days 60``
    Rolling out-of-sample inference over the most recent N trading days per
    ticker. Every anchor day ``t`` predicts the next trading day's close; the
    N-1 historical pairs are reconciled immediately against the actual close
    and the latest anchor produces the pending next-business-day forecast.

``--mode daily --target-date YYYY-MM-DD``
    1) Reconcile pending predictions (``actual_close IS NULL``) whose target
       session is now available in ``stock_ohlcv``.
    2) Read the trailing 100 trading days up to ``target_date`` per ticker,
       predict the next weekday close with both models, and upsert.

Usage
-----
    python -m src.inference.predict --mode backfill --days 60 --version v1
    python -m src.inference.predict --mode daily --target-date 2026-12-14 --version v1
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from sqlalchemy import Column, Date, DateTime, Integer, MetaData, Numeric, String, Table, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from src.db import TICKERS, get_engine
from src.features.model_features import (
    build_model_inputs,
    build_stationary_features,
    coerce_merged_numeric,
    drop_incomplete_feature_rows,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("inference.predict")

MODELS_ROOT = Path(__file__).resolve().parents[2] / "models"
DAILY_LOOKBACK_TRADING_DAYS = 100
# Extra rows read in backfill mode on top of (days + lookback) to cover the
# 3-row lag warm-up of the stationary features with a safety margin.
BACKFILL_WARMUP_ROWS = 20

MODEL_XGBOOST = "xgboost"
MODEL_LSTM = "lstm"

_metadata = MetaData()
model_predictions_table = Table(
    "model_predictions",
    _metadata,
    Column("id", Integer, primary_key=True),
    Column("ticker", String(10), nullable=False),
    Column("trade_date", Date, nullable=False),
    Column("target_date", Date, nullable=False),
    Column("model_name", String(30), nullable=False),
    Column("model_version", String(50), nullable=False),
    Column("predicted_close", Numeric, nullable=False),
    Column("actual_close", Numeric),
    Column("abs_error", Numeric),
    Column("pct_error", Numeric),
    Column("created_at", DateTime, nullable=False),
)

_MERGED_SELECT = """
    SELECT
        o.ticker, o.trade_date, o.open, o.high, o.low, o.close, o.adj_close, o.volume,
        i.sma_20, i.ema_12, i.ema_26, i.rsi_14, i.macd, i.macd_signal,
        i.bb_upper, i.bb_lower, i.return_1d, i.return_5d, i.volume_change
    FROM stock_ohlcv o
    INNER JOIN stock_indicators i
        ON o.ticker = i.ticker AND o.trade_date = i.trade_date
    WHERE o.ticker = :ticker
      AND (CAST(:end_date AS DATE) IS NULL OR o.trade_date <= CAST(:end_date AS DATE))
    ORDER BY o.trade_date DESC
    LIMIT :limit
"""


# --------------------------------------------------------------------------- #
# Artifacts
# --------------------------------------------------------------------------- #
@dataclass
class TickerArtifacts:
    """Versioned, pinned model artifacts for one ticker."""

    ticker: str
    version: str
    feature_columns: list[str]
    lookback_window: int
    scaler: Any
    xgb_model: Any
    onnx_session: ort.InferenceSession
    onnx_input_name: str
    onnx_output_name: str

    def predict_returns(
        self, X_tab: np.ndarray, X_seq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (xgboost_pred_return, lstm_pred_return) as float64 1-D arrays."""
        xgb_pred = np.asarray(self.xgb_model.predict(X_tab), dtype=np.float64).reshape(-1)
        lstm_pred = np.asarray(
            self.onnx_session.run(
                [self.onnx_output_name], {self.onnx_input_name: X_seq.astype(np.float32)}
            )[0],
            dtype=np.float64,
        ).reshape(-1)
        return xgb_pred, lstm_pred


def load_ticker_artifacts(
    ticker: str, version: str, models_root: Path = MODELS_ROOT
) -> TickerArtifacts:
    """Load metadata.json, feature scaler, XGBoost (joblib) and LSTM (ONNX) for one ticker."""
    ticker_dir = models_root / version / ticker
    metadata_path = ticker_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing model metadata: {metadata_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("model_version") not in (None, version):
        raise ValueError(
            f"{metadata_path} declares model_version={metadata.get('model_version')!r}, "
            f"expected {version!r}."
        )
    feature_columns = list(metadata["feature_columns"])
    lookback_window = int(metadata["lookback_window"])

    scaler = joblib.load(ticker_dir / "feature_scaler.joblib")
    n_in = getattr(scaler, "n_features_in_", len(feature_columns))
    if n_in != len(feature_columns):
        raise ValueError(
            f"{ticker}: scaler expects {n_in} features but metadata lists {len(feature_columns)}."
        )

    xgb_model = joblib.load(ticker_dir / "xgboost_model.joblib")

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(ticker_dir / "lstm_model.onnx"),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    return TickerArtifacts(
        ticker=ticker,
        version=version,
        feature_columns=feature_columns,
        lookback_window=lookback_window,
        scaler=scaler,
        xgb_model=xgb_model,
        onnx_session=session,
        onnx_input_name=session.get_inputs()[0].name,
        onnx_output_name=session.get_outputs()[0].name,
    )


# --------------------------------------------------------------------------- #
# Data access & helpers
# --------------------------------------------------------------------------- #
def fetch_trailing_window(
    engine: Engine, ticker: str, limit: int, end_date: date | None = None
) -> pd.DataFrame:
    """Read the trailing ``limit`` merged OHLCV + indicator rows (ascending) up to end_date."""
    with engine.connect() as conn:
        df = pd.read_sql(
            text(_MERGED_SELECT),
            conn,
            params={"ticker": ticker, "end_date": end_date, "limit": int(limit)},
        )
    if df.empty:
        return df
    return coerce_merged_numeric(df)


def next_weekday(d: date) -> date:
    """Next business day (Mon-Fri) strictly after d. Exchange holidays are reconciled later."""
    nxt = d + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def _prepare_features(raw_df: pd.DataFrame, artifacts: TickerArtifacts) -> pd.DataFrame:
    feat_df = build_stationary_features(raw_df)
    missing = [c for c in artifacts.feature_columns if c not in feat_df.columns]
    if missing:
        raise KeyError(f"{artifacts.ticker}: feature builder did not produce columns {missing}.")
    return drop_incomplete_feature_rows(feat_df, artifacts.feature_columns)


def _error_fields(predicted: float, actual: float | None) -> dict[str, float | None]:
    if actual is None or not np.isfinite(actual):
        return {"actual_close": None, "abs_error": None, "pct_error": None}
    abs_err = abs(actual - predicted)
    pct_err = abs_err / actual * 100.0 if actual != 0 else None
    return {
        "actual_close": round(float(actual), 6),
        "abs_error": round(float(abs_err), 6),
        "pct_error": round(float(pct_err), 6) if pct_err is not None else None,
    }


def _build_prediction_records(
    ticker: str,
    version: str,
    trade_dates: list[date],
    target_dates: list[date],
    current_closes: np.ndarray,
    actual_closes: list[float | None],
    preds_by_model: dict[str, np.ndarray],
) -> list[dict]:
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    records: list[dict] = []
    for model_name, pred_returns in preds_by_model.items():
        predicted_closes = current_closes * (1.0 + pred_returns)
        for i, trade_dt in enumerate(trade_dates):
            predicted = float(predicted_closes[i])
            records.append(
                {
                    "ticker": ticker,
                    "trade_date": trade_dt,
                    "target_date": target_dates[i],
                    "model_name": model_name,
                    "model_version": version,
                    "predicted_close": round(predicted, 6),
                    **_error_fields(predicted, actual_closes[i]),
                    "created_at": now_utc,
                }
            )
    return records


def upsert_predictions(engine: Engine, records: list[dict]) -> int:
    """Idempotent UPSERT on UNIQUE (ticker, target_date, model_name, model_version)."""
    if not records:
        return 0
    stmt = pg_insert(model_predictions_table).values(records)
    stmt = stmt.on_conflict_do_update(
        index_elements=["ticker", "target_date", "model_name", "model_version"],
        set_={
            "trade_date": stmt.excluded.trade_date,
            "predicted_close": stmt.excluded.predicted_close,
            "actual_close": stmt.excluded.actual_close,
            "abs_error": stmt.excluded.abs_error,
            "pct_error": stmt.excluded.pct_error,
            "created_at": stmt.excluded.created_at,
        },
    )
    with engine.begin() as conn:
        conn.execute(stmt)
    return len(records)


# --------------------------------------------------------------------------- #
# Backfill mode
# --------------------------------------------------------------------------- #
def backfill_ticker(
    engine: Engine, artifacts: TickerArtifacts, days: int
) -> list[dict]:
    """Rolling out-of-sample inference over the most recent ``days`` trading days."""
    ticker = artifacts.ticker
    limit = days + artifacts.lookback_window + BACKFILL_WARMUP_ROWS
    raw_df = fetch_trailing_window(engine, ticker, limit=limit)
    if raw_df.empty:
        raise ValueError(f"{ticker}: no merged OHLCV + indicator rows in PostgreSQL.")

    feat_df = _prepare_features(raw_df, artifacts)
    n_rows = len(feat_df)
    min_rows = days + artifacts.lookback_window - 1
    if n_rows < min_rows:
        raise ValueError(f"{ticker}: only {n_rows} complete rows, need >= {min_rows}.")

    end_indices = list(range(n_rows - days, n_rows))
    X_tab, X_seq = build_model_inputs(
        feat_df,
        artifacts.scaler,
        artifacts.feature_columns,
        artifacts.lookback_window,
        end_indices,
    )
    xgb_pred, lstm_pred = artifacts.predict_returns(X_tab, X_seq)

    dates = feat_df["trade_date"].tolist()
    closes = feat_df["close"].to_numpy(dtype=np.float64)

    trade_dates = [dates[t] for t in end_indices]
    current_closes = closes[end_indices]
    target_dates: list[date] = []
    actual_closes: list[float | None] = []
    for t in end_indices:
        if t + 1 < n_rows:
            target_dates.append(dates[t + 1])          # actual next trading session
            actual_closes.append(float(closes[t + 1]))
        else:
            target_dates.append(next_weekday(dates[t]))  # pending next-business-day forecast
            actual_closes.append(None)

    return _build_prediction_records(
        ticker,
        artifacts.version,
        trade_dates,
        target_dates,
        current_closes,
        actual_closes,
        {MODEL_XGBOOST: xgb_pred, MODEL_LSTM: lstm_pred},
    )


def run_backfill(engine: Engine, version: str, days: int) -> None:
    if days < 2:
        raise ValueError("--days must be >= 2 for backfill mode.")
    total = 0
    for ticker in TICKERS:
        artifacts = load_ticker_artifacts(ticker, version)
        records = backfill_ticker(engine, artifacts, days)
        written = upsert_predictions(engine, records)
        total += written
        latest = [r for r in records if r["actual_close"] is None]
        pending_str = ", ".join(
            f"{r['model_name']}={r['predicted_close']:.2f}" for r in latest
        )
        logger.info(
            "%s backfill: upserted %d rows (%d reconciled, %d pending -> %s) | %s",
            ticker,
            written,
            written - len(latest),
            len(latest),
            latest[0]["target_date"] if latest else "-",
            pending_str,
        )
    logger.info("Backfill complete: %d prediction rows upserted (version=%s).", total, version)


# --------------------------------------------------------------------------- #
# Daily mode
# --------------------------------------------------------------------------- #
_RECONCILE_SQL = text(
    """
    WITH matched AS (
        SELECT p.id, s.trade_date AS session_date, s.close AS session_close
        FROM model_predictions p
        JOIN LATERAL (
            SELECT o.trade_date, o.close
            FROM stock_ohlcv o
            WHERE o.ticker = p.ticker
              AND o.trade_date > p.trade_date
            ORDER BY o.trade_date ASC
            LIMIT 1
        ) s ON TRUE
        WHERE p.actual_close IS NULL
          AND p.target_date <= :target_date
          AND s.trade_date <= :target_date
    )
    UPDATE model_predictions AS p
    SET actual_close = m.session_close,
        abs_error    = ABS(m.session_close - p.predicted_close),
        pct_error    = ABS(m.session_close - p.predicted_close)
                       / NULLIF(m.session_close, 0) * 100.0,
        -- If the forecast weekday was an exchange holiday, re-label the row to
        -- the actual next session (guarded against unique-key collisions).
        target_date  = m.session_date
    FROM matched m
    WHERE p.id = m.id
      AND NOT EXISTS (
          SELECT 1 FROM model_predictions q
          WHERE q.ticker = p.ticker
            AND q.model_name = p.model_name
            AND q.model_version = p.model_version
            AND q.target_date = m.session_date
            AND q.id <> p.id
      )
    """
)


def reconcile_pending(engine: Engine, target_date: date) -> int:
    """Fill actual_close / abs_error / pct_error for pending rows whose session has closed."""
    with engine.begin() as conn:
        result = conn.execute(_RECONCILE_SQL, {"target_date": target_date})
        return int(result.rowcount or 0)


def daily_ticker(
    engine: Engine, artifacts: TickerArtifacts, target_date: date
) -> list[dict]:
    """Predict the next weekday close from the trailing 100 trading days up to target_date."""
    ticker = artifacts.ticker
    raw_df = fetch_trailing_window(
        engine, ticker, limit=DAILY_LOOKBACK_TRADING_DAYS, end_date=target_date
    )
    if raw_df.empty:
        raise ValueError(f"{ticker}: no merged rows on/before {target_date}.")

    feat_df = _prepare_features(raw_df, artifacts)
    if len(feat_df) < artifacts.lookback_window:
        raise ValueError(
            f"{ticker}: only {len(feat_df)} complete rows, need {artifacts.lookback_window}."
        )

    anchor_idx = len(feat_df) - 1
    anchor_date: date = feat_df["trade_date"].iloc[anchor_idx]
    if anchor_date != target_date:
        logger.warning(
            "%s: no trading row on %s; using latest available session %s as anchor.",
            ticker,
            target_date,
            anchor_date,
        )

    X_tab, X_seq = build_model_inputs(
        feat_df,
        artifacts.scaler,
        artifacts.feature_columns,
        artifacts.lookback_window,
        [anchor_idx],
    )
    xgb_pred, lstm_pred = artifacts.predict_returns(X_tab, X_seq)
    current_close = feat_df["close"].to_numpy(dtype=np.float64)[[anchor_idx]]

    return _build_prediction_records(
        ticker,
        artifacts.version,
        [anchor_date],
        [next_weekday(anchor_date)],
        current_close,
        [None],
        {MODEL_XGBOOST: xgb_pred, MODEL_LSTM: lstm_pred},
    )


def run_daily(engine: Engine, version: str, target_date: date) -> None:
    reconciled = reconcile_pending(engine, target_date)
    logger.info("Reconciled %d pending prediction rows (target_date <= %s).", reconciled, target_date)

    total = 0
    for ticker in TICKERS:
        artifacts = load_ticker_artifacts(ticker, version)
        records = daily_ticker(engine, artifacts, target_date)
        total += upsert_predictions(engine, records)
        logger.info(
            "%s daily: anchor=%s close-> target=%s | %s",
            ticker,
            records[0]["trade_date"],
            records[0]["target_date"],
            ", ".join(f"{r['model_name']}={r['predicted_close']:.2f}" for r in records),
        )
    logger.info("Daily inference complete: %d prediction rows upserted (version=%s).", total, version)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch inference: XGBoost (joblib) + LSTM (onnxruntime) -> model_predictions"
    )
    parser.add_argument("--version", default="v1", help="Model artifact version (default: v1).")
    parser.add_argument(
        "--mode", choices=["backfill", "daily"], default="daily", help="Inference mode."
    )
    parser.add_argument(
        "--days", type=int, default=60, help="Trading days to backfill (backfill mode)."
    )
    parser.add_argument(
        "--target-date",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(),
        default=None,
        help="Anchor trading date YYYY-MM-DD for daily mode (default: today).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    engine = get_engine()
    try:
        if args.mode == "backfill":
            run_backfill(engine, version=args.version, days=args.days)
        else:
            run_daily(engine, version=args.version, target_date=args.target_date or date.today())
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
