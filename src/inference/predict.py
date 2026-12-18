"""Lightweight production batch inference (XGBoost via joblib + LSTM via onnxruntime).

Azure 2 GB VM memory & anti-leakage discipline (Overview v4, Section 3.4 #5, #6, #10):
    * NO ``torch`` / ``tensorflow`` imports anywhere in this module.
    * The LSTM is executed exclusively through ``onnxruntime.InferenceSession`` (CPU).
    * XGBoost and the TRAIN-fitted feature scaler are loaded via ``joblib``.
    * Feature vectors are built by ``src.features.engineer`` and
      ``src.features.model_features`` (identical to offline training).
    * Recursive ``T+2..T+5`` extrapolation runs strictly in-memory on temporary
      DataFrame copies and NEVER writes synthetic rows to ``stock_ohlcv`` or
      ``stock_indicators``.

Capabilities
------------
1. Historical Backtest Overlay & Reconciled Log Backfill (``--backfill-days 60``):
   Runs strictly causal out-of-sample ``horizon_step=1`` inference over the trailing
   N completed trading days per ticker and immediately reconciles ``actual_close``,
   ``abs_error``, and ``pct_error`` against ``stock_ohlcv`` (zero ``None`` on
   completed historical rows), followed by ``T+1..T+5`` forecasts from the latest
   session.
2. Daily Primary ``T+1`` + Recursive ``T+2..T+5`` Forecast (default daily run):
   Reconciles pending ``model_predictions`` and user ``saved_forecasts`` whose
   ``target_date`` is now present in ``stock_ohlcv``, then generates ``horizon_step=1``
   (primary ``T+1``) and ``horizon_step=2..5`` (recursive ``T+2..T+5`` skipping
   weekends) with ``expected_pct_change`` and Vietnamese ``trend_label``
   (``'Tăng'`` / ``'Giảm'``).
3. Admin MLOps Audit Logging:
   Records every execution into ``pipeline_runs``.

Usage
-----
    python -m src.inference.predict --backfill-days 60
    python -m src.inference.predict
    python -m src.inference.predict --target-date 2026-12-14 --version v1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from sqlalchemy import (
    Column,
    Date,
    DateTime,
    Float,
    Integer,
    MetaData,
    Numeric,
    SmallInteger,
    String,
    Table,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from src.db import TICKERS, get_engine
from src.features.engineer import compute_indicators_for_ticker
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
DAILY_LOOKBACK_TRADING_DAYS = 120
BACKFILL_WARMUP_ROWS = 25
DEFAULT_MAX_HORIZON = 5
VOLUME_AVG_WINDOW = 5

MODEL_XGBOOST = "xgboost"
MODEL_LSTM = "lstm"

TREND_UP = "Tăng"
TREND_DOWN = "Giảm"

_metadata = MetaData()
model_predictions_table = Table(
    "model_predictions",
    _metadata,
    Column("id", Integer, primary_key=True),
    Column("ticker", String(10), nullable=False),
    Column("trade_date", Date, nullable=False),
    Column("target_date", Date, nullable=False),
    Column("horizon_step", SmallInteger, nullable=False),
    Column("model_name", String(30), nullable=False),
    Column("model_version", String(50), nullable=False),
    Column("predicted_close", Numeric, nullable=False),
    Column("expected_pct_change", Float, nullable=False),
    Column("trend_label", String(16), nullable=False),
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

    def predict_xgb_returns(self, X_tab: np.ndarray) -> np.ndarray:
        """Predict next-step return(s) using XGBoost (float64 1-D array)."""
        return np.asarray(self.xgb_model.predict(X_tab), dtype=np.float64).reshape(-1)

    def predict_lstm_returns(self, X_seq: np.ndarray) -> np.ndarray:
        """Predict next-step return(s) using LSTM ONNX session (float64 1-D array)."""
        return np.asarray(
            self.onnx_session.run(
                [self.onnx_output_name],
                {self.onnx_input_name: X_seq.astype(np.float32)},
            )[0],
            dtype=np.float64,
        ).reshape(-1)

    def predict_returns(
        self, X_tab: np.ndarray, X_seq: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (xgboost_pred_return, lstm_pred_return) as float64 1-D arrays."""
        return self.predict_xgb_returns(X_tab), self.predict_lstm_returns(X_seq)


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
# Data access & computation helpers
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


def fetch_actual_closes_map(
    engine: Engine, ticker: str, target_dates: list[date]
) -> dict[date, float]:
    """Fetch existing actual closes from stock_ohlcv for a list of target dates."""
    if not target_dates:
        return {}
    query = text(
        """
        SELECT trade_date, close
        FROM stock_ohlcv
        WHERE ticker = :ticker
          AND trade_date = ANY(:target_dates)
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(
            query, {"ticker": ticker, "target_dates": list(set(target_dates))}
        ).fetchall()
    return {row[0]: float(row[1]) for row in rows}


def next_weekday(d: date) -> date:
    """Next business day (Mon-Fri) strictly after d. Exchange holidays reconcile post-close."""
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


def compute_trend_fields(predicted_close: float, reference_close: float) -> tuple[float, str]:
    """Compute expected % change relative to latest actual close and Vietnamese trend badge."""
    raw_pct = (
        ((predicted_close - reference_close) / reference_close) * 100.0
        if reference_close != 0.0
        else 0.0
    )
    rounded_pct = round(float(raw_pct), 6)
    if rounded_pct == 0.0:
        rounded_pct = 0.0
    trend_label = TREND_UP if raw_pct >= 0.0 else TREND_DOWN
    return rounded_pct, trend_label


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


def _make_prediction_record(
    *,
    ticker: str,
    version: str,
    trade_dt: date,
    target_dt: date,
    horizon_step: int,
    model_name: str,
    predicted_close: float,
    reference_actual_close: float,
    actual_close: float | None,
    created_at: datetime,
) -> dict[str, Any]:
    pred_rounded = round(float(predicted_close), 6)
    expected_pct, trend_label = compute_trend_fields(pred_rounded, float(reference_actual_close))
    return {
        "ticker": ticker,
        "trade_date": trade_dt,
        "target_date": target_dt,
        "horizon_step": int(horizon_step),
        "model_name": model_name,
        "model_version": version,
        "predicted_close": pred_rounded,
        "expected_pct_change": expected_pct,
        "trend_label": trend_label,
        **_error_fields(pred_rounded, actual_close),
        "created_at": created_at,
    }


def upsert_predictions(engine: Engine, records: list[dict[str, Any]], chunk_size: int = 500) -> int:
    """Idempotent UPSERT on UNIQUE (ticker, trade_date, target_date, horizon_step, model_name, model_version)."""
    if not records:
        return 0

    total = 0
    with engine.begin() as conn:
        for i in range(0, len(records), chunk_size):
            batch = records[i : i + chunk_size]
            stmt = pg_insert(model_predictions_table).values(batch)
            stmt = stmt.on_conflict_do_update(
                index_elements=[
                    "ticker",
                    "trade_date",
                    "target_date",
                    "horizon_step",
                    "model_name",
                    "model_version",
                ],
                set_={
                    "predicted_close": stmt.excluded.predicted_close,
                    "expected_pct_change": stmt.excluded.expected_pct_change,
                    "trend_label": stmt.excluded.trend_label,
                    "actual_close": func.coalesce(
                        stmt.excluded.actual_close, model_predictions_table.c.actual_close
                    ),
                    "abs_error": func.coalesce(
                        stmt.excluded.abs_error, model_predictions_table.c.abs_error
                    ),
                    "pct_error": func.coalesce(
                        stmt.excluded.pct_error, model_predictions_table.c.pct_error
                    ),
                    "created_at": stmt.excluded.created_at,
                },
            )
            conn.execute(stmt)
            total += len(batch)
    return total


# --------------------------------------------------------------------------- #
# 1. Historical Backtest Overlay & Reconciled Log Backfill (--backfill-days 60)
# --------------------------------------------------------------------------- #
def backfill_ticker(
    engine: Engine,
    artifacts: TickerArtifacts,
    days: int,
    end_date: date | None = None,
) -> list[dict[str, Any]]:
    """Strictly causal historical inference (horizon_step=1) over trailing ``days`` completed trading days.

    Every anchor day ``t`` uses only historical features on/before ``dates[t]`` to predict
    the completed trading session ``dates[t + 1]``, immediately reconciling ``actual_close``,
    ``abs_error``, and ``pct_error`` so historical backtest overlays and MAE/MAPE metric
    cards contain 100% verified values (zero ``None`` on completed sessions).
    """
    if days < 1:
        raise ValueError("backfill days must be >= 1.")

    ticker = artifacts.ticker
    limit = days + 1 + artifacts.lookback_window + BACKFILL_WARMUP_ROWS
    raw_df = fetch_trailing_window(engine, ticker, limit=limit, end_date=end_date)
    if raw_df.empty:
        raise ValueError(f"{ticker}: no merged OHLCV + indicator rows in PostgreSQL.")

    feat_df = _prepare_features(raw_df, artifacts)
    n_rows = len(feat_df)
    min_rows = days + artifacts.lookback_window
    if n_rows < min_rows:
        raise ValueError(
            f"{ticker}: only {n_rows} complete feature rows, need >= {min_rows} for {days} completed days."
        )

    # Anchor indices t in [n_rows - 1 - days .. n_rows - 2], predicting completed targets [n_rows - days .. n_rows - 1]
    end_indices = list(range(n_rows - 1 - days, n_rows - 1))
    X_tab, X_seq = build_model_inputs(
        feat_df,
        artifacts.scaler,
        artifacts.feature_columns,
        artifacts.lookback_window,
        end_indices,
    )
    xgb_pred_returns, lstm_pred_returns = artifacts.predict_returns(X_tab, X_seq)

    dates = feat_df["trade_date"].tolist()
    closes = feat_df["close"].to_numpy(dtype=np.float64)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    records: list[dict[str, Any]] = []
    for model_name, pred_returns in (
        (MODEL_XGBOOST, xgb_pred_returns),
        (MODEL_LSTM, lstm_pred_returns),
    ):
        for idx_pos, t in enumerate(end_indices):
            anchor_close = float(closes[t])
            actual_next_close = float(closes[t + 1])
            pred_close = anchor_close * (1.0 + float(pred_returns[idx_pos]))
            records.append(
                _make_prediction_record(
                    ticker=ticker,
                    version=artifacts.version,
                    trade_dt=dates[t],
                    target_dt=dates[t + 1],
                    horizon_step=1,
                    model_name=model_name,
                    predicted_close=pred_close,
                    reference_actual_close=anchor_close,
                    actual_close=actual_next_close,
                    created_at=now_utc,
                )
            )
    return records


def run_backfill(
    engine: Engine,
    version: str,
    days: int,
    end_date: date | None = None,
) -> int:
    """Run causal historical backfill across all 7 tickers and return total rows upserted."""
    if days < 1:
        raise ValueError("--backfill-days must be >= 1.")

    total = 0
    for ticker in TICKERS:
        artifacts = load_ticker_artifacts(ticker, version)
        records = backfill_ticker(engine, artifacts, days=days, end_date=end_date)
        written = upsert_predictions(engine, records)
        total += written
        unreconciled = sum(1 for r in records if r["actual_close"] is None)
        logger.info(
            "%s historical backfill (%dd): upserted %d rows (%d reconciled, %d pending) [%s -> %s]",
            ticker,
            days,
            written,
            written - unreconciled,
            unreconciled,
            records[0]["target_date"],
            records[-1]["target_date"],
        )
    logger.info(
        "Historical backfill complete: %d reconciled prediction rows upserted (version=%s).",
        total,
        version,
    )
    return total


# --------------------------------------------------------------------------- #
# 2. Primary T+1 & Recursive T+2..T+5 Short-Term Forecast (In-Memory Only)
# --------------------------------------------------------------------------- #
def _recursive_roll_forward_for_model(
    *,
    base_ohlcv_df: pd.DataFrame,
    artifacts: TickerArtifacts,
    model_name: str,
    anchor_date: date,
    anchor_actual_close: float,
    step1_target_date: date,
    step1_predicted_close: float,
    max_horizon: int,
    actual_closes_lookup: dict[date, float],
    created_at: datetime,
) -> list[dict[str, Any]]:
    """Generate horizon_step=2..max_horizon forecasts strictly in memory for a single model.

    Appends each predicted synthetic close as O=H=L=C=adj_close with trailing 5-day
    average volume in an isolated DataFrame copy, recomputes exact rolling indicators
    and stationary features in memory, and evaluates XGBoost or LSTM-ONNX.
    """
    records: list[dict[str, Any]] = []
    if max_horizon < 2:
        return records

    work_ohlcv = (
        base_ohlcv_df[
            ["ticker", "trade_date", "open", "high", "low", "close", "adj_close", "volume"]
        ]
        .copy()
        .reset_index(drop=True)
    )

    prev_target_date = step1_target_date
    prev_pred_close = float(step1_predicted_close)

    for step in range(2, max_horizon + 1):
        avg_vol_5d = float(work_ohlcv["volume"].tail(VOLUME_AVG_WINDOW).mean())
        synthetic_row = pd.DataFrame(
            [
                {
                    "ticker": artifacts.ticker,
                    "trade_date": prev_target_date,
                    "open": prev_pred_close,
                    "high": prev_pred_close,
                    "low": prev_pred_close,
                    "close": prev_pred_close,
                    "adj_close": prev_pred_close,
                    "volume": max(avg_vol_5d, 0.0),
                }
            ]
        )
        work_ohlcv = pd.concat([work_ohlcv, synthetic_row], ignore_index=True)

        # Recompute technical indicators & stationary features strictly in memory
        ind_df = compute_indicators_for_ticker(work_ohlcv)
        merged_df = work_ohlcv.merge(ind_df, on=["ticker", "trade_date"], how="inner")
        merged_df = coerce_merged_numeric(merged_df)
        feat_df = _prepare_features(merged_df, artifacts)

        if len(feat_df) < artifacts.lookback_window:
            raise ValueError(
                f"{artifacts.ticker} ({model_name} step={step}): insufficient feature rows "
                f"({len(feat_df)} < {artifacts.lookback_window})."
            )

        last_idx = len(feat_df) - 1
        X_tab, X_seq = build_model_inputs(
            feat_df,
            artifacts.scaler,
            artifacts.feature_columns,
            artifacts.lookback_window,
            [last_idx],
        )

        if model_name == MODEL_XGBOOST:
            step_return = float(artifacts.predict_xgb_returns(X_tab)[0])
        else:
            step_return = float(artifacts.predict_lstm_returns(X_seq)[0])

        step_pred_close = prev_pred_close * (1.0 + step_return)
        step_target_date = next_weekday(prev_target_date)

        records.append(
            _make_prediction_record(
                ticker=artifacts.ticker,
                version=artifacts.version,
                trade_dt=anchor_date,
                target_dt=step_target_date,
                horizon_step=step,
                model_name=model_name,
                predicted_close=step_pred_close,
                reference_actual_close=anchor_actual_close,
                actual_close=actual_closes_lookup.get(step_target_date),
                created_at=created_at,
            )
        )

        prev_target_date = step_target_date
        prev_pred_close = step_pred_close

    return records


def forecast_horizons_for_ticker(
    engine: Engine,
    artifacts: TickerArtifacts,
    target_date: date | None = None,
    max_horizon: int = DEFAULT_MAX_HORIZON,
) -> list[dict[str, Any]]:
    """Generate primary T+1 (horizon_step=1) and recursive T+2..T+5 (horizon_step=2..5) forecasts."""
    if not 1 <= max_horizon <= 5:
        raise ValueError(f"max_horizon must be between 1 and 5, got {max_horizon}.")

    ticker = artifacts.ticker
    raw_df = fetch_trailing_window(
        engine, ticker, limit=DAILY_LOOKBACK_TRADING_DAYS, end_date=target_date
    )
    if raw_df.empty:
        raise ValueError(f"{ticker}: no merged OHLCV + indicator rows on/before {target_date}.")

    feat_df = _prepare_features(raw_df, artifacts)
    if len(feat_df) < artifacts.lookback_window:
        raise ValueError(
            f"{ticker}: only {len(feat_df)} complete rows, need {artifacts.lookback_window}."
        )

    anchor_idx = len(feat_df) - 1
    anchor_date: date = feat_df["trade_date"].iloc[anchor_idx]
    if target_date is not None and anchor_date != target_date:
        logger.info(
            "%s: using latest available trading session %s on/before %s as anchor.",
            ticker,
            anchor_date,
            target_date,
        )

    anchor_actual_close = float(feat_df["close"].iloc[anchor_idx])

    # Pre-compute future weekday target dates T+1..T+max_horizon & check if any already exist in DB
    future_dates: list[date] = []
    cur_dt = anchor_date
    for _ in range(max_horizon):
        cur_dt = next_weekday(cur_dt)
        future_dates.append(cur_dt)
    actual_closes_lookup = fetch_actual_closes_map(engine, ticker, future_dates)

    # Primary T+1 (horizon_step = 1) directly from real persisted features & 30-day sequence
    X_tab_1, X_seq_1 = build_model_inputs(
        feat_df,
        artifacts.scaler,
        artifacts.feature_columns,
        artifacts.lookback_window,
        [anchor_idx],
    )
    xgb_ret_1, lstm_ret_1 = artifacts.predict_returns(X_tab_1, X_seq_1)

    step1_target = future_dates[0]
    xgb_close_1 = anchor_actual_close * (1.0 + float(xgb_ret_1[0]))
    lstm_close_1 = anchor_actual_close * (1.0 + float(lstm_ret_1[0]))
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    records: list[dict[str, Any]] = [
        _make_prediction_record(
            ticker=ticker,
            version=artifacts.version,
            trade_dt=anchor_date,
            target_dt=step1_target,
            horizon_step=1,
            model_name=MODEL_XGBOOST,
            predicted_close=xgb_close_1,
            reference_actual_close=anchor_actual_close,
            actual_close=actual_closes_lookup.get(step1_target),
            created_at=now_utc,
        ),
        _make_prediction_record(
            ticker=ticker,
            version=artifacts.version,
            trade_dt=anchor_date,
            target_dt=step1_target,
            horizon_step=1,
            model_name=MODEL_LSTM,
            predicted_close=lstm_close_1,
            reference_actual_close=anchor_actual_close,
            actual_close=actual_closes_lookup.get(step1_target),
            created_at=now_utc,
        ),
    ]

    # Recursive T+2..T+max_horizon strictly in memory on isolated copies per model
    base_ohlcv = raw_df[raw_df["trade_date"] <= anchor_date].copy()
    for model_name, step1_close in (
        (MODEL_XGBOOST, xgb_close_1),
        (MODEL_LSTM, lstm_close_1),
    ):
        records.extend(
            _recursive_roll_forward_for_model(
                base_ohlcv_df=base_ohlcv,
                artifacts=artifacts,
                model_name=model_name,
                anchor_date=anchor_date,
                anchor_actual_close=anchor_actual_close,
                step1_target_date=step1_target,
                step1_predicted_close=step1_close,
                max_horizon=max_horizon,
                actual_closes_lookup=actual_closes_lookup,
                created_at=now_utc,
            )
        )

    return sorted(records, key=lambda r: (r["horizon_step"], r["model_name"]))


# --------------------------------------------------------------------------- #
# 3. Reconciliation (model_predictions + saved_forecasts) & pipeline_runs Audit
# --------------------------------------------------------------------------- #
_RECONCILE_PREDICTIONS_EXACT_SQL = text(
    """
    UPDATE model_predictions AS p
    SET actual_close = o.close,
        abs_error    = ROUND(ABS(o.close - p.predicted_close), 6),
        pct_error    = ROUND(ABS(o.close - p.predicted_close) / NULLIF(o.close, 0) * 100.0, 6)
    FROM stock_ohlcv AS o
    WHERE p.actual_close IS NULL
      AND o.ticker = p.ticker
      AND o.trade_date = p.target_date
      AND (CAST(:as_of_date AS DATE) IS NULL OR o.trade_date <= CAST(:as_of_date AS DATE))
    """
)

_RECONCILE_PREDICTIONS_HOLIDAY_SQL = text(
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
          AND p.horizon_step = 1
          AND s.trade_date > p.target_date
          AND (CAST(:as_of_date AS DATE) IS NULL OR s.trade_date <= CAST(:as_of_date AS DATE))
    )
    UPDATE model_predictions AS p
    SET actual_close = m.session_close,
        abs_error    = ROUND(ABS(m.session_close - p.predicted_close), 6),
        pct_error    = ROUND(ABS(m.session_close - p.predicted_close) / NULLIF(m.session_close, 0) * 100.0, 6),
        target_date  = m.session_date
    FROM matched m
    WHERE p.id = m.id
      AND NOT EXISTS (
          SELECT 1 FROM model_predictions q
          WHERE q.ticker = p.ticker
            AND q.trade_date = p.trade_date
            AND q.target_date = m.session_date
            AND q.horizon_step = p.horizon_step
            AND q.model_name = p.model_name
            AND q.model_version = p.model_version
            AND q.id <> p.id
      )
    """
)

_RECONCILE_SAVED_FORECASTS_SQL = text(
    """
    UPDATE saved_forecasts AS sf
    SET actual_close  = o.close,
        abs_error     = ROUND(ABS(o.close - sf.predicted_close), 6),
        pct_error     = ROUND(ABS(o.close - sf.predicted_close) / NULLIF(o.close, 0) * 100.0, 6),
        reconciled_at = NOW()
    FROM stock_ohlcv AS o
    WHERE sf.actual_close IS NULL
      AND o.ticker = sf.ticker
      AND o.trade_date = sf.target_date
      AND (CAST(:as_of_date AS DATE) IS NULL OR o.trade_date <= CAST(:as_of_date AS DATE))
    """
)


def reconcile_pending(engine: Engine, as_of_date: date | None = None) -> int:
    """Reconcile pending model_predictions rows whose target session is now in stock_ohlcv."""
    with engine.begin() as conn:
        exact_res = conn.execute(_RECONCILE_PREDICTIONS_EXACT_SQL, {"as_of_date": as_of_date})
        holiday_res = conn.execute(_RECONCILE_PREDICTIONS_HOLIDAY_SQL, {"as_of_date": as_of_date})
        return int((exact_res.rowcount or 0) + (holiday_res.rowcount or 0))


def reconcile_saved_forecasts(engine: Engine, as_of_date: date | None = None) -> int:
    """Auto-reconcile unreconciled user saved_forecasts entries whose target_date exists in stock_ohlcv."""
    with engine.begin() as conn:
        res = conn.execute(_RECONCILE_SAVED_FORECASTS_SQL, {"as_of_date": as_of_date})
        return int(res.rowcount or 0)


def start_pipeline_run(
    engine: Engine,
    job_type: str = "batch_inference",
    trigger_source: str = "cli",
    triggered_by_user_id: int | None = None,
    summary_message: str = "Running batch inference...",
) -> int:
    """Insert (or attach to pre-created PIPELINE_RUN_ID) a 'running' audit record in pipeline_runs."""
    existing_env_id = (os.getenv("PIPELINE_RUN_ID") or "").strip()
    if existing_env_id.isdigit():
        existing_id = int(existing_env_id)
        with engine.begin() as conn:
            updated = conn.execute(
                text(
                    """
                    UPDATE pipeline_runs
                    SET summary_message = :summary_message
                    WHERE id = :run_id
                    RETURNING id
                    """
                ),
                {"summary_message": summary_message, "run_id": existing_id},
            ).scalar_one_or_none()
            if updated is not None:
                return int(updated)

    started_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    with engine.begin() as conn:
        run_id = conn.execute(
            text(
                """
                INSERT INTO pipeline_runs (
                    job_type, trigger_source, triggered_by_user_id,
                    status, started_at, records_affected, summary_message
                )
                VALUES (
                    :job_type, :trigger_source, :triggered_by_user_id,
                    'running', :started_at, 0, :summary_message
                )
                RETURNING id
                """
            ),
            {
                "job_type": job_type,
                "trigger_source": trigger_source,
                "triggered_by_user_id": triggered_by_user_id,
                "started_at": started_utc,
                "summary_message": summary_message,
            },
        ).scalar_one()
    return int(run_id)


def finish_pipeline_run(
    engine: Engine,
    run_id: int,
    status: str,
    records_affected: int,
    summary_message: str,
) -> None:
    """Finalize a pipeline_runs audit record with 'success' or 'failed'."""
    finished_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE pipeline_runs
                SET status           = :status,
                    finished_at      = :finished_at,
                    records_affected = :records_affected,
                    summary_message  = :summary_message
                WHERE id = :run_id
                """
            ),
            {
                "status": status,
                "finished_at": finished_utc,
                "records_affected": int(records_affected),
                "summary_message": summary_message,
                "run_id": int(run_id),
            },
        )


def run_daily(
    engine: Engine,
    version: str,
    target_date: date | None = None,
    max_horizon: int = DEFAULT_MAX_HORIZON,
) -> dict[str, int]:
    """Reconcile pending predictions & saved_forecasts, then generate T+1..T+max_horizon forecasts."""
    reconciled_preds = reconcile_pending(engine, as_of_date=target_date)
    reconciled_saved = reconcile_saved_forecasts(engine, as_of_date=target_date)
    logger.info(
        "Reconciled %d model_predictions row(s) and %d saved_forecasts row(s).",
        reconciled_preds,
        reconciled_saved,
    )

    upserted = 0
    for ticker in TICKERS:
        artifacts = load_ticker_artifacts(ticker, version)
        records = forecast_horizons_for_ticker(
            engine,
            artifacts,
            target_date=target_date,
            max_horizon=max_horizon,
        )
        upserted += upsert_predictions(engine, records)

        t1_rows = [r for r in records if r["horizon_step"] == 1]
        t5_rows = [r for r in records if r["horizon_step"] == max_horizon]
        t1_summary = ", ".join(
            f"{r['model_name']}={r['predicted_close']:.2f} ({r['trend_label']} {r['expected_pct_change']:+.2f}%)"
            for r in t1_rows
        )
        t5_target = t5_rows[0]["target_date"] if t5_rows else t1_rows[0]["target_date"]
        logger.info(
            "%s multi-horizon (anchor=%s -> T+1=%s .. T+%d=%s): T+1 [%s]",
            ticker,
            t1_rows[0]["trade_date"],
            t1_rows[0]["target_date"],
            max_horizon,
            t5_target,
            t1_summary,
        )

    logger.info(
        "Multi-horizon inference complete: %d forecast rows upserted (T+1..T+%d, version=%s).",
        upserted,
        max_horizon,
        version,
    )
    return {
        "reconciled_predictions": reconciled_preds,
        "reconciled_saved_forecasts": reconciled_saved,
        "forecast_rows_upserted": upserted,
    }


def execute_inference_job(
    engine: Engine,
    *,
    version: str = "v1",
    backfill_days: int = 0,
    target_date: date | None = None,
    max_horizon: int = DEFAULT_MAX_HORIZON,
    trigger_source: str = "cli",
    triggered_by_user_id: int | None = None,
) -> dict[str, Any]:
    """Orchestrate backfill + multi-horizon daily forecast + reconciliation + pipeline_runs logging."""
    run_id = start_pipeline_run(
        engine,
        job_type="batch_inference",
        trigger_source=trigger_source,
        triggered_by_user_id=triggered_by_user_id,
        summary_message=(
            f"Starting batch inference (version={version}, backfill_days={backfill_days}, "
            f"horizons=1..{max_horizon})."
        ),
    )
    records_affected = 0
    try:
        backfilled_rows = 0
        if backfill_days and backfill_days > 0:
            backfilled_rows = run_backfill(
                engine,
                version=version,
                days=backfill_days,
                end_date=target_date,
            )
            records_affected += backfilled_rows

        daily_stats = run_daily(
            engine,
            version=version,
            target_date=target_date,
            max_horizon=max_horizon,
        )
        records_affected += (
            daily_stats["forecast_rows_upserted"]
            + daily_stats["reconciled_predictions"]
            + daily_stats["reconciled_saved_forecasts"]
        )

        parts: list[str] = []
        if backfilled_rows:
            parts.append(f"backfilled {backfilled_rows} reconciled historical rows ({backfill_days}d)")
        parts.append(
            f"upserted {daily_stats['forecast_rows_upserted']} T+1..T+{max_horizon} forecast rows"
        )
        parts.append(
            f"reconciled {daily_stats['reconciled_predictions']} model_predictions & "
            f"{daily_stats['reconciled_saved_forecasts']} saved_forecasts"
        )
        summary = f"Batch inference ({version}) succeeded: " + "; ".join(parts) + "."

        finish_pipeline_run(
            engine,
            run_id=run_id,
            status="success",
            records_affected=records_affected,
            summary_message=summary,
        )
        return {
            "pipeline_run_id": run_id,
            "backfilled_rows": backfilled_rows,
            **daily_stats,
            "records_affected": records_affected,
            "summary_message": summary,
        }
    except Exception as exc:
        err_msg = f"Batch inference ({version}) failed: {type(exc).__name__}: {exc}"
        logger.error(err_msg)
        finish_pipeline_run(
            engine,
            run_id=run_id,
            status="failed",
            records_affected=records_affected,
            summary_message=err_msg[:1000],
        )
        raise


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch inference: XGBoost (joblib) + LSTM (onnxruntime) -> model_predictions"
    )
    parser.add_argument(
        "--version",
        default=os.getenv("MODEL_VERSION", "v1"),
        help="Model artifact version (default: v1).",
    )
    parser.add_argument(
        "--backfill-days",
        type=int,
        default=0,
        help="Number of completed historical trading days to causally backfill & reconcile (e.g. 60).",
    )
    parser.add_argument(
        "--horizons",
        type=int,
        default=DEFAULT_MAX_HORIZON,
        help="Max short-term forecast horizon steps T+1..T+H (1..5, default: 5).",
    )
    parser.add_argument(
        "--target-date",
        type=lambda s: datetime.strptime(s, "%Y-%m-%d").date(),
        default=None,
        help="Optional anchor trading date YYYY-MM-DD (default: latest session in stock_ohlcv).",
    )
    parser.add_argument(
        "--trigger-source",
        default=os.getenv("PIPELINE_TRIGGER_SOURCE", "cli"),
        help="Audit trigger_source logged in pipeline_runs (cli, cron, airflow, admin_api).",
    )
    parser.add_argument(
        "--triggered-by-user-id",
        type=int,
        default=None,
        help="Optional Admin user ID when triggered from /api/admin/ops/*.",
    )
    # Legacy v3 CLI flags accepted for backward compatibility
    parser.add_argument(
        "--mode",
        choices=["backfill", "daily"],
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--days",
        type=int,
        default=60,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    backfill_days = int(args.backfill_days or 0)
    if args.mode == "backfill" and backfill_days == 0:
        backfill_days = int(args.days)

    engine = get_engine()
    try:
        execute_inference_job(
            engine,
            version=args.version,
            backfill_days=backfill_days,
            target_date=args.target_date,
            max_horizon=args.horizons,
            trigger_source=args.trigger_source,
            triggered_by_user_id=args.triggered_by_user_id,
        )
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
