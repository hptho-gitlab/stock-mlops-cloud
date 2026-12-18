"""Public forecast overlays, T+1..T+5 horizons, reconciled logs, and offline benchmarks."""

from __future__ import annotations

from collections import defaultdict
from datetime import date
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.config import settings
from src.api.database import get_db
from src.api.routers.market import get_ticker_metadata_or_404
from src.api.schemas import (
    BacktestOverlayPoint,
    BenchmarkMetricRow,
    BenchmarksResponse,
    CrossTickerModelSummary,
    FutureHorizonForecastItem,
    LiveModelMetricSummary,
    RecentPredictionLogItem,
    TickerForecastsResponse,
    model_display_name,
)

router = APIRouter(prefix="/api", tags=["Forecasts & Model Benchmarks"])


def _uncertainty_note_for_step(step: int) -> str:
    if step <= 1:
        return "Dự báo trực tiếp phiên kế tiếp (T+1) trên dữ liệu thực tế đã đóng cửa."
    if step <= 3:
        return f"Ngoại suy đệ quy ngắn hạn (T+{step}); độ bất định tăng dần theo từng bước."
    return f"Ngoại suy đệ quy đa bước (T+{step}); sai số tích lũy cao hơn dự báo T+1."


def _resolve_trend(
    predicted_close: float,
    reference_close: float | None,
    stored_pct: Any,
    stored_trend: Any,
) -> tuple[float, str]:
    if stored_pct is not None:
        pct = round(float(stored_pct), 6)
    elif reference_close is not None and reference_close != 0.0:
        pct = round(((predicted_close - reference_close) / reference_close) * 100.0, 6)
    else:
        pct = 0.0

    if stored_trend in ("Tăng", "Giảm"):
        trend = str(stored_trend)
    else:
        trend = "Tăng" if pct >= 0.0 else "Giảm"
    return pct, trend


@router.get("/forecasts/{ticker}", response_model=TickerForecastsResponse)
def get_ticker_forecasts(
    ticker: str,
    model_version: str = Query(default=settings.default_model_version),
    overlay_days: int = Query(default=60, ge=15, le=120),
    log_days: int = Query(default=30, ge=5, le=120),
    db: Session = Depends(get_db),
) -> TickerForecastsResponse:
    """Return 30-60d backtest overlay, T+1..T+5 forecasts, reconciled log, and live metrics."""
    meta = get_ticker_metadata_or_404(db, ticker)
    clean_ticker = meta["ticker"]

    latest_ohlcv = (
        db.execute(
            text(
                """
                SELECT trade_date, close
                FROM stock_ohlcv
                WHERE ticker = :ticker
                ORDER BY trade_date DESC
                LIMIT 1
                """
            ),
            {"ticker": clean_ticker},
        )
        .mappings()
        .first()
    )
    latest_trade_date: date | None = latest_ohlcv["trade_date"] if latest_ohlcv else None
    latest_close: float | None = (
        round(float(latest_ohlcv["close"]), 6) if latest_ohlcv else None
    )

    # 1. Historical reconciled horizon_step=1 rows (used for backtest_overlay + live_metrics)
    reconciled_rows = (
        db.execute(
            text(
                """
                SELECT DISTINCT ON (p.target_date, p.model_name)
                    p.id,
                    p.trade_date,
                    p.target_date,
                    p.model_name,
                    p.predicted_close,
                    p.actual_close,
                    p.abs_error,
                    p.pct_error,
                    o.close AS anchor_close
                FROM model_predictions p
                LEFT JOIN stock_ohlcv o
                    ON o.ticker = p.ticker AND o.trade_date = p.trade_date
                WHERE p.ticker = :ticker
                  AND p.model_version = :model_version
                  AND p.horizon_step = 1
                  AND p.actual_close IS NOT NULL
                ORDER BY p.target_date DESC, p.model_name ASC, p.trade_date DESC, p.id DESC
                """
            ),
            {"ticker": clean_ticker, "model_version": model_version},
        )
        .mappings()
        .all()
    )

    # Group reconciled rows by completed target_date for the backtest overlay chart
    by_target_date: dict[date, dict[str, Any]] = {}
    per_model_reconciled: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in reconciled_rows:
        t_dt: date = row["target_date"]
        m_name = str(row["model_name"]).lower()
        pred_val = round(float(row["predicted_close"]), 6)
        act_val = round(float(row["actual_close"]), 6)
        abs_err = (
            round(float(row["abs_error"]), 6)
            if row["abs_error"] is not None
            else round(abs(act_val - pred_val), 6)
        )
        pct_err = (
            round(float(row["pct_error"]), 6)
            if row["pct_error"] is not None
            else (round(abs_err / act_val * 100.0, 6) if act_val != 0 else 0.0)
        )

        slot = by_target_date.setdefault(
            t_dt,
            {
                "target_date": t_dt,
                "actual_close": act_val,
                "xgboost_predicted_close": None,
                "lstm_predicted_close": None,
                "xgboost_abs_error": None,
                "lstm_abs_error": None,
                "xgboost_pct_error": None,
                "lstm_pct_error": None,
            },
        )
        if m_name in ("xgboost", "lstm"):
            slot[f"{m_name}_predicted_close"] = pred_val
            slot[f"{m_name}_abs_error"] = abs_err
            slot[f"{m_name}_pct_error"] = pct_err

        per_model_reconciled[m_name].append(
            {
                "predicted_close": pred_val,
                "actual_close": act_val,
                "anchor_close": (
                    float(row["anchor_close"])
                    if row["anchor_close"] is not None
                    else act_val
                ),
            }
        )

    overlay_dates_asc = sorted(by_target_date.keys())[-overlay_days:]
    backtest_overlay = [
        BacktestOverlayPoint(**by_target_date[dt]) for dt in overlay_dates_asc
    ]

    # 2. Live metrics aggregated over reconciled rows per model (real verified numbers)
    live_metrics: dict[str, LiveModelMetricSummary] = {}
    for m_name in ("xgboost", "lstm"):
        m_rows = per_model_reconciled.get(m_name, [])
        if m_rows:
            preds = np.array([r["predicted_close"] for r in m_rows], dtype=np.float64)
            actuals = np.array([r["actual_close"] for r in m_rows], dtype=np.float64)
            anchors = np.array([r["anchor_close"] for r in m_rows], dtype=np.float64)
            errors = actuals - preds
            denom = np.where(actuals == 0.0, 1e-8, actuals)

            rmse = round(float(np.sqrt(np.mean(errors**2))), 6)
            mae = round(float(np.mean(np.abs(errors))), 6)
            mape = round(float(np.mean(np.abs(errors) / denom) * 100.0), 6)
            dir_acc = round(
                float(np.mean(np.sign(preds - anchors) == np.sign(actuals - anchors)) * 100.0),
                4,
            )
            live_metrics[m_name] = LiveModelMetricSummary(
                model_name=m_name,
                display_name=model_display_name(m_name),
                rmse=rmse,
                mae=mae,
                mape=mape,
                directional_accuracy=dir_acc,
                reconciled_count=len(m_rows),
            )
        else:
            live_metrics[m_name] = LiveModelMetricSummary(
                model_name=m_name,
                display_name=model_display_name(m_name),
                rmse=0.0,
                mae=0.0,
                mape=0.0,
                directional_accuracy=0.0,
                reconciled_count=0,
            )

    # 3. Future Multi-Horizon Forecasts (T+1 primary + T+2..T+5 recursive) from latest anchor date
    future_rows = (
        db.execute(
            text(
                """
                SELECT
                    p.id,
                    p.ticker,
                    p.model_name,
                    p.model_version,
                    p.trade_date,
                    p.target_date,
                    p.horizon_step,
                    p.predicted_close,
                    p.expected_pct_change,
                    p.trend_label,
                    o.close AS reference_close
                FROM model_predictions p
                LEFT JOIN stock_ohlcv o
                    ON o.ticker = p.ticker AND o.trade_date = p.trade_date
                WHERE p.ticker = :ticker
                  AND p.model_version = :model_version
                  AND p.trade_date = (
                      SELECT MAX(trade_date)
                      FROM model_predictions
                      WHERE ticker = :ticker AND model_version = :model_version
                  )
                ORDER BY p.horizon_step ASC,
                         CASE WHEN LOWER(p.model_name) = 'xgboost' THEN 0 ELSE 1 END ASC
                """
            ),
            {"ticker": clean_ticker, "model_version": model_version},
        )
        .mappings()
        .all()
    )

    future_forecasts: list[FutureHorizonForecastItem] = []
    for frow in future_rows:
        step = int(frow["horizon_step"])
        m_name = str(frow["model_name"]).lower()
        pred_val = round(float(frow["predicted_close"]), 6)
        ref_close = (
            round(float(frow["reference_close"]), 6)
            if frow["reference_close"] is not None
            else latest_close
        )
        pct, trend = _resolve_trend(
            pred_val,
            ref_close,
            frow["expected_pct_change"],
            frow["trend_label"],
        )
        future_forecasts.append(
            FutureHorizonForecastItem(
                id=int(frow["id"]),
                ticker=clean_ticker,
                model_name=m_name,
                display_name=model_display_name(m_name),
                model_version=str(frow["model_version"]),
                trade_date=frow["trade_date"],
                target_date=frow["target_date"],
                horizon_step=step,
                horizon_label=f"T+{step}",
                is_primary=(step == 1),
                is_recursive=(step >= 2),
                uncertainty_note=_uncertainty_note_for_step(step),
                reference_close=ref_close,
                predicted_close=pred_val,
                expected_pct_change=pct,
                trend_label=trend,
            )
        )

    # 4. Recent prediction log (horizon_step=1): pending next-day + reconciled trailing sessions
    recent_rows = (
        db.execute(
            text(
                """
                WITH recent_dates AS (
                    SELECT DISTINCT p.target_date
                    FROM model_predictions p
                    WHERE p.ticker = :ticker
                      AND p.model_version = :model_version
                      AND p.horizon_step = 1
                    ORDER BY p.target_date DESC
                    LIMIT :log_days
                )
                SELECT DISTINCT ON (p.target_date, p.model_name)
                    p.id,
                    p.ticker,
                    p.trade_date,
                    p.target_date,
                    p.horizon_step,
                    p.model_name,
                    p.model_version,
                    p.predicted_close,
                    p.expected_pct_change,
                    p.trend_label,
                    p.actual_close,
                    p.abs_error,
                    p.pct_error,
                    o.close AS reference_close
                FROM model_predictions p
                INNER JOIN recent_dates rd ON rd.target_date = p.target_date
                LEFT JOIN stock_ohlcv o
                    ON o.ticker = p.ticker AND o.trade_date = p.trade_date
                WHERE p.ticker = :ticker
                  AND p.model_version = :model_version
                  AND p.horizon_step = 1
                ORDER BY p.target_date DESC, p.model_name ASC, p.trade_date DESC, p.id DESC
                """
            ),
            {
                "ticker": clean_ticker,
                "model_version": model_version,
                "log_days": log_days,
            },
        )
        .mappings()
        .all()
    )

    recent_log: list[RecentPredictionLogItem] = []
    for rrow in recent_rows:
        m_name = str(rrow["model_name"]).lower()
        pred_val = round(float(rrow["predicted_close"]), 6)
        ref_close = (
            round(float(rrow["reference_close"]), 6)
            if rrow["reference_close"] is not None
            else None
        )
        pct, trend = _resolve_trend(
            pred_val,
            ref_close,
            rrow["expected_pct_change"],
            rrow["trend_label"],
        )
        is_eval = rrow["actual_close"] is not None
        act_val = round(float(rrow["actual_close"]), 6) if is_eval else None
        abs_val = (
            round(float(rrow["abs_error"]), 6)
            if rrow["abs_error"] is not None
            else (round(abs(act_val - pred_val), 6) if act_val is not None else None)
        )
        pct_err_val = (
            round(float(rrow["pct_error"]), 6)
            if rrow["pct_error"] is not None
            else (
                round(abs_val / act_val * 100.0, 6)
                if (abs_val is not None and act_val)
                else None
            )
        )
        recent_log.append(
            RecentPredictionLogItem(
                id=int(rrow["id"]),
                ticker=clean_ticker,
                trade_date=rrow["trade_date"],
                target_date=rrow["target_date"],
                horizon_step=int(rrow["horizon_step"]),
                model_name=m_name,
                display_name=model_display_name(m_name),
                model_version=str(rrow["model_version"]),
                predicted_close=pred_val,
                expected_pct_change=pct,
                trend_label=trend,
                actual_close=act_val,
                abs_error=abs_val,
                pct_error=pct_err_val,
                evaluation_status="evaluated" if is_eval else "pending",
                evaluation_status_label="Đã đối soát" if is_eval else "Chờ giá đóng cửa",
            )
        )

    return TickerForecastsResponse(
        ticker=clean_ticker,
        company_name=meta["company_name"],
        market=meta["market"],
        sector=meta["sector"],
        currency=meta["currency"],
        model_version=model_version,
        latest_trade_date=latest_trade_date,
        latest_close=latest_close,
        overlay_days=overlay_days,
        log_days=log_days,
        backtest_overlay=backtest_overlay,
        future_forecasts=future_forecasts,
        recent_log=recent_log,
        live_metrics=live_metrics,
    )


@router.get("/benchmarks", response_model=BenchmarksResponse)
def get_model_benchmarks(
    ticker: str = Query(default="AAPL"),
    model_version: str = Query(default=settings.default_model_version),
    db: Session = Depends(get_db),
) -> BenchmarksResponse:
    """Return chronological out-of-sample test metrics for a ticker + 7-stock cross-ticker summary."""
    meta = get_ticker_metadata_or_404(db, ticker)
    selected_tk = meta["ticker"]

    rows = (
        db.execute(
            text(
                """
                SELECT DISTINCT ON (m.ticker, LOWER(m.model_name))
                    m.ticker,
                    COALESCE(t.company_name, m.ticker) AS company_name,
                    LOWER(m.model_name) AS model_name,
                    m.model_version,
                    m.split_type,
                    m.rmse,
                    m.mae,
                    m.mape,
                    m.directional_accuracy,
                    m.evaluated_at
                FROM model_metrics m
                LEFT JOIN tickers t ON t.ticker = m.ticker
                WHERE m.model_version = :model_version
                  AND m.split_type = 'test'
                ORDER BY m.ticker ASC,
                         LOWER(m.model_name) ASC,
                         m.evaluated_at DESC,
                         m.id DESC
                """
            ),
            {"model_version": model_version},
        )
        .mappings()
        .all()
    )

    all_metrics: list[BenchmarkMetricRow] = []
    by_model: dict[str, list[BenchmarkMetricRow]] = defaultdict(list)
    by_ticker_map: dict[str, dict[str, BenchmarkMetricRow]] = defaultdict(dict)

    for r in rows:
        m_name = str(r["model_name"]).lower()
        item = BenchmarkMetricRow(
            ticker=str(r["ticker"]),
            company_name=str(r["company_name"]),
            model_name=m_name,
            display_name=model_display_name(m_name),
            model_version=str(r["model_version"]),
            split_type=str(r["split_type"]),
            rmse=round(float(r["rmse"]), 6),
            mae=round(float(r["mae"]), 6),
            mape=round(float(r["mape"]), 6),
            directional_accuracy=round(float(r["directional_accuracy"]), 4),
            evaluated_at=r["evaluated_at"],
        )
        all_metrics.append(item)
        by_model[m_name].append(item)
        by_ticker_map[item.ticker][m_name] = item

    # Sort selected_ticker_metrics consistently: XGBoost then LSTM (ONNX)
    model_order = {"xgboost": 0, "lstm": 1}
    selected_metrics = sorted(
        [m for m in all_metrics if m.ticker == selected_tk],
        key=lambda x: model_order.get(x.model_name, 99),
    )

    rmse_wins: dict[str, int] = defaultdict(int)
    mae_wins: dict[str, int] = defaultdict(int)
    da_wins: dict[str, int] = defaultdict(int)

    for _, pair in by_ticker_map.items():
        if "xgboost" in pair and "lstm" in pair:
            xgb_m, lstm_m = pair["xgboost"], pair["lstm"]
            rmse_wins["xgboost" if xgb_m.rmse <= lstm_m.rmse else "lstm"] += 1
            mae_wins["xgboost" if xgb_m.mae <= lstm_m.mae else "lstm"] += 1
            da_wins[
                "xgboost"
                if xgb_m.directional_accuracy >= lstm_m.directional_accuracy
                else "lstm"
            ] += 1

    cross_summary: list[CrossTickerModelSummary] = []
    for m_name in sorted(by_model.keys(), key=lambda k: model_order.get(k, 99)):
        m_list = by_model[m_name]
        n = len(m_list)
        cross_summary.append(
            CrossTickerModelSummary(
                model_name=m_name,
                display_name=model_display_name(m_name),
                tickers_evaluated=n,
                avg_rmse=round(sum(x.rmse for x in m_list) / n, 6),
                avg_mae=round(sum(x.mae for x in m_list) / n, 6),
                avg_mape=round(sum(x.mape for x in m_list) / n, 6),
                avg_directional_accuracy=round(
                    sum(x.directional_accuracy for x in m_list) / n, 4
                ),
                rmse_wins=rmse_wins[m_name],
                mae_wins=mae_wins[m_name],
                directional_accuracy_wins=da_wins[m_name],
            )
        )

    return BenchmarksResponse(
        ticker=selected_tk,
        company_name=meta["company_name"],
        model_version=model_version,
        split_type="test",
        selected_ticker_metrics=selected_metrics,
        cross_ticker_summary=cross_summary,
        all_tickers_metrics=sorted(
            all_metrics,
            key=lambda x: (x.ticker, model_order.get(x.model_name, 99)),
        ),
    )
