"""Public market catalog and OHLCV + technical indicator endpoints (`/api/market/*`)."""

from __future__ import annotations

from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.config import settings
from src.api.database import get_db
from src.api.schemas import (
    MarketOhlcvResponse,
    MarketTickerItem,
    MarketTickersResponse,
    OhlcvIndicatorCandle,
    T1ModelForecastSummary,
    model_display_name,
)

router = APIRouter(prefix="/api/market", tags=["Market & Technical Indicators"])

VALID_TIMEFRAMES = {"60D", "6M", "1Y", "ALL"}


def _to_float(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    return round(float(val), digits)


def get_ticker_metadata_or_404(db: Session, ticker: str) -> dict[str, Any]:
    """Resolve active ticker metadata from `tickers` or raise HTTP 404."""
    clean_ticker = (ticker or "").strip().upper()
    row = (
        db.execute(
            text(
                """
                SELECT ticker, company_name, market, sector, currency, is_active
                FROM tickers
                WHERE ticker = :ticker
                """
            ),
            {"ticker": clean_ticker},
        )
        .mappings()
        .first()
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy mã cổ phiếu '{clean_ticker}' trong danh mục hệ thống.",
        )
    return dict(row)


def fetch_enriched_tickers(
    db: Session,
    *,
    model_version: str = "v1",
    only_tickers: list[str] | None = None,
    market: str | None = None,
    sector: str | None = None,
) -> dict[str, MarketTickerItem]:
    """Load tickers enriched with latest close, prev_close, daily_change_pct, and T+1 forecasts."""
    price_rows = (
        db.execute(
            text(
                """
                WITH ranked_ohlcv AS (
                    SELECT
                        o.ticker,
                        o.trade_date,
                        o.close,
                        o.volume,
                        ROW_NUMBER() OVER (
                            PARTITION BY o.ticker ORDER BY o.trade_date DESC
                        ) AS rn
                    FROM stock_ohlcv o
                ),
                latest_prices AS (
                    SELECT
                        r1.ticker,
                        r1.trade_date AS latest_trade_date,
                        r1.close AS latest_close,
                        r1.volume AS latest_volume,
                        r2.close AS prev_close
                    FROM ranked_ohlcv r1
                    LEFT JOIN ranked_ohlcv r2
                        ON r1.ticker = r2.ticker AND r2.rn = 2
                    WHERE r1.rn = 1
                )
                SELECT
                    t.ticker,
                    t.company_name,
                    t.market,
                    t.sector,
                    t.currency,
                    lp.latest_trade_date,
                    lp.latest_close,
                    lp.prev_close,
                    lp.latest_volume
                FROM tickers t
                LEFT JOIN latest_prices lp ON lp.ticker = t.ticker
                WHERE t.is_active = TRUE
                  AND (CAST(:market AS VARCHAR) IS NULL OR UPPER(t.market) = UPPER(CAST(:market AS VARCHAR)))
                  AND (CAST(:sector AS VARCHAR) IS NULL OR UPPER(t.sector) = UPPER(CAST(:sector AS VARCHAR)))
                ORDER BY t.ticker ASC
                """
            ),
            {"market": market, "sector": sector},
        )
        .mappings()
        .all()
    )

    allowed_set = {tk.upper() for tk in only_tickers} if only_tickers is not None else None

    forecast_rows = (
        db.execute(
            text(
                """
                SELECT DISTINCT ON (p.ticker, p.model_name)
                    p.ticker,
                    p.model_name,
                    p.model_version,
                    p.trade_date,
                    p.target_date,
                    p.horizon_step,
                    p.predicted_close,
                    p.expected_pct_change,
                    p.trend_label
                FROM model_predictions p
                WHERE p.horizon_step = 1
                  AND p.model_version = :model_version
                ORDER BY p.ticker, p.model_name, p.trade_date DESC, p.target_date DESC, p.id DESC
                """
            ),
            {"model_version": model_version},
        )
        .mappings()
        .all()
    )

    forecasts_by_ticker: dict[str, dict[str, T1ModelForecastSummary]] = {}
    for frow in forecast_rows:
        tk = str(frow["ticker"])
        if allowed_set is not None and tk not in allowed_set:
            continue
        m_name = str(frow["model_name"]).lower()
        pct = float(frow["expected_pct_change"] or 0.0)
        t_label = frow["trend_label"] if frow["trend_label"] in ("Tăng", "Giảm") else ("Tăng" if pct >= 0 else "Giảm")
        forecasts_by_ticker.setdefault(tk, {})[m_name] = T1ModelForecastSummary(
            model_name=m_name,
            display_name=model_display_name(m_name),
            model_version=str(frow["model_version"]),
            trade_date=frow["trade_date"],
            target_date=frow["target_date"],
            horizon_step=1,
            predicted_close=round(float(frow["predicted_close"]), 6),
            expected_pct_change=round(pct, 6),
            trend_label=t_label,
        )

    items: dict[str, MarketTickerItem] = {}
    for row in price_rows:
        tk = str(row["ticker"])
        if allowed_set is not None and tk not in allowed_set:
            continue

        close_val = _to_float(row["latest_close"], 6)
        prev_val = _to_float(row["prev_close"], 6)
        daily_chg: float | None = None
        daily_chg_pct: float | None = None
        if close_val is not None and prev_val is not None and prev_val != 0.0:
            daily_chg = round(close_val - prev_val, 6)
            daily_chg_pct = round(((close_val - prev_val) / prev_val) * 100.0, 4)

        items[tk] = MarketTickerItem(
            ticker=tk,
            company_name=str(row["company_name"]),
            market=str(row["market"]),
            sector=str(row["sector"]),
            currency=str(row["currency"]),
            latest_trade_date=row["latest_trade_date"],
            close=close_val,
            prev_close=prev_val,
            daily_change=daily_chg,
            daily_change_pct=daily_chg_pct,
            volume=int(row["latest_volume"]) if row["latest_volume"] is not None else None,
            t1_forecasts=forecasts_by_ticker.get(tk, {}),
        )
    return items


@router.get("/tickers", response_model=MarketTickersResponse)
def list_market_tickers(
    market: str | None = Query(default=None, description="Optional market filter (e.g. US)"),
    sector: str | None = Query(default=None, description="Optional sector filter (e.g. Technology)"),
    model_version: str = Query(default=settings.default_model_version),
    db: Session = Depends(get_db),
) -> MarketTickersResponse:
    """Return active tickers enriched with latest prices, daily % change, and T+1 forecasts."""
    enriched_map = fetch_enriched_tickers(
        db,
        model_version=model_version,
        market=market,
        sector=sector,
    )
    ordered = list(enriched_map.values())
    return MarketTickersResponse(count=len(ordered), tickers=ordered)


@router.get("/ohlcv/{ticker}", response_model=MarketOhlcvResponse)
def get_ticker_ohlcv_with_indicators(
    ticker: str,
    timeframe: str = Query(default="60D", description="Timeframe: 60D | 6M | 1Y | ALL"),
    db: Session = Depends(get_db),
) -> MarketOhlcvResponse:
    """Return ascending OHLCV candlesticks joined with rolling technical indicators."""
    meta = get_ticker_metadata_or_404(db, ticker)
    clean_ticker = meta["ticker"]
    tf = (timeframe or "60D").strip().upper()
    if tf not in VALID_TIMEFRAMES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Khung thời gian '{timeframe}' không hợp lệ. Chọn một trong: 60D, 6M, 1Y, ALL.",
        )

    latest_dt: date | None = db.execute(
        text("SELECT MAX(trade_date) FROM stock_ohlcv WHERE ticker = :ticker"),
        {"ticker": clean_ticker},
    ).scalar()

    if latest_dt is None:
        return MarketOhlcvResponse(
            ticker=clean_ticker,
            company_name=meta["company_name"],
            market=meta["market"],
            sector=meta["sector"],
            currency=meta["currency"],
            timeframe=tf,
            count=0,
            candles=[],
        )

    base_cols = """
        o.trade_date, o.open, o.high, o.low, o.close, o.adj_close, o.volume,
        i.sma_20, i.ema_12, i.ema_26, i.rsi_14, i.macd, i.macd_signal,
        i.bb_upper, i.bb_lower, i.return_1d, i.return_5d, i.volume_change
    """

    if tf == "60D":
        rows = (
            db.execute(
                text(
                    f"""
                    SELECT * FROM (
                        SELECT {base_cols}
                        FROM stock_ohlcv o
                        LEFT JOIN stock_indicators i
                            ON o.ticker = i.ticker AND o.trade_date = i.trade_date
                        WHERE o.ticker = :ticker
                        ORDER BY o.trade_date DESC
                        LIMIT 60
                    ) sub
                    ORDER BY sub.trade_date ASC
                    """
                ),
                {"ticker": clean_ticker},
            )
            .mappings()
            .all()
        )
    elif tf in ("6M", "1Y"):
        interval_expr = "6 months" if tf == "6M" else "1 year"
        rows = (
            db.execute(
                text(
                    f"""
                    SELECT {base_cols}
                    FROM stock_ohlcv o
                    LEFT JOIN stock_indicators i
                        ON o.ticker = i.ticker AND o.trade_date = i.trade_date
                    WHERE o.ticker = :ticker
                      AND o.trade_date >= (CAST(:latest_dt AS DATE) - INTERVAL '{interval_expr}')
                    ORDER BY o.trade_date ASC
                    """
                ),
                {"ticker": clean_ticker, "latest_dt": latest_dt},
            )
            .mappings()
            .all()
        )
    else:  # ALL
        rows = (
            db.execute(
                text(
                    f"""
                    SELECT {base_cols}
                    FROM stock_ohlcv o
                    LEFT JOIN stock_indicators i
                        ON o.ticker = i.ticker AND o.trade_date = i.trade_date
                    WHERE o.ticker = :ticker
                    ORDER BY o.trade_date ASC
                    """
                ),
                {"ticker": clean_ticker},
            )
            .mappings()
            .all()
        )

    candles = [
        OhlcvIndicatorCandle(
            trade_date=r["trade_date"],
            open=float(r["open"]),
            high=float(r["high"]),
            low=float(r["low"]),
            close=float(r["close"]),
            adj_close=float(r["adj_close"]),
            volume=int(r["volume"]),
            sma_20=_to_float(r["sma_20"]),
            ema_12=_to_float(r["ema_12"]),
            ema_26=_to_float(r["ema_26"]),
            rsi_14=_to_float(r["rsi_14"]),
            macd=_to_float(r["macd"]),
            macd_signal=_to_float(r["macd_signal"]),
            bb_upper=_to_float(r["bb_upper"]),
            bb_lower=_to_float(r["bb_lower"]),
            return_1d=_to_float(r["return_1d"]),
            return_5d=_to_float(r["return_5d"]),
            volume_change=_to_float(r["volume_change"]),
        )
        for r in rows
    ]

    return MarketOhlcvResponse(
        ticker=clean_ticker,
        company_name=meta["company_name"],
        market=meta["market"],
        sector=meta["sector"],
        currency=meta["currency"],
        timeframe=tf,
        count=len(candles),
        candles=candles,
    )
