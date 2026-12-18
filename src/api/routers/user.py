"""Authenticated User endpoints (`/api/user/*`): Watchlist & Saved Forecasts Journal."""

from __future__ import annotations

from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.auth import get_current_user
from src.api.config import settings
from src.api.database import get_db
from src.api.routers.market import fetch_enriched_tickers, get_ticker_metadata_or_404
from src.api.schemas import (
    CreateSavedForecastRequest,
    DeleteActionResponse,
    SavedForecastItem,
    SavedForecastListResponse,
    UpdateSavedForecastNoteRequest,
    WatchlistItem,
    WatchlistMutationResponse,
    WatchlistResponse,
    model_display_name,
)

router = APIRouter(prefix="/api/user", tags=["User Watchlist & Forecast Journal"])


def _format_saved_forecast_row(row: Any) -> SavedForecastItem:
    m_name = str(row["model_name"]).lower()
    is_eval = row["actual_close"] is not None
    step = int(row["horizon_step"])
    return SavedForecastItem(
        id=int(row["id"]),
        user_id=int(row["user_id"]),
        ticker=str(row["ticker"]),
        company_name=str(row["company_name"]),
        trade_date=row["trade_date"],
        target_date=row["target_date"],
        horizon_step=step,
        horizon_label=f"T+{step}",
        model_name=m_name,
        display_name=model_display_name(m_name),
        model_version=str(row["model_version"]),
        predicted_close=round(float(row["predicted_close"]), 6),
        trend_label=str(row["trend_label"]),
        expected_pct_change=round(float(row["expected_pct_change"]), 6),
        personal_note=row["personal_note"],
        actual_close=round(float(row["actual_close"]), 6) if is_eval else None,
        abs_error=round(float(row["abs_error"]), 6) if row["abs_error"] is not None else None,
        pct_error=round(float(row["pct_error"]), 6) if row["pct_error"] is not None else None,
        evaluation_status="evaluated" if is_eval else "pending",
        evaluation_status_label="Đã đối soát" if is_eval else "Chờ đối soát",
        created_at=row["created_at"],
        reconciled_at=row["reconciled_at"],
    )


# --------------------------------------------------------------------------- #
# 1. User Watchlist
# --------------------------------------------------------------------------- #
@router.get("/watchlist", response_model=WatchlistResponse)
def get_user_watchlist(
    model_version: str = Query(default=settings.default_model_version),
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WatchlistResponse:
    """Return current user's pinned tickers enriched with latest price, % change, and T+1 forecasts."""
    pinned_rows = (
        db.execute(
            text(
                """
                SELECT ticker, created_at
                FROM user_watchlist
                WHERE user_id = :user_id
                ORDER BY created_at DESC, ticker ASC
                """
            ),
            {"user_id": int(current_user["id"])},
        )
        .mappings()
        .all()
    )

    if not pinned_rows:
        return WatchlistResponse(count=0, items=[])

    pinned_tickers = [str(r["ticker"]) for r in pinned_rows]
    enriched_map = fetch_enriched_tickers(
        db,
        model_version=model_version,
        only_tickers=pinned_tickers,
    )

    items: list[WatchlistItem] = []
    for prow in pinned_rows:
        tk = str(prow["ticker"])
        market_item = enriched_map.get(tk)
        if market_item is not None:
            items.append(
                WatchlistItem(
                    **market_item.model_dump(),
                    pinned_at=prow["created_at"],
                )
            )

    return WatchlistResponse(count=len(items), items=items)


@router.post("/watchlist/{ticker}", response_model=WatchlistMutationResponse)
def pin_watchlist_ticker(
    ticker: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WatchlistMutationResponse:
    """Idempotently pin a ticker into the authenticated user's watchlist."""
    meta = get_ticker_metadata_or_404(db, ticker)
    clean_ticker = meta["ticker"]

    db.execute(
        text(
            """
            INSERT INTO user_watchlist (user_id, ticker)
            VALUES (:user_id, :ticker)
            ON CONFLICT (user_id, ticker) DO NOTHING
            """
        ),
        {"user_id": int(current_user["id"]), "ticker": clean_ticker},
    )
    db.commit()
    return WatchlistMutationResponse(
        status="pinned",
        ticker=clean_ticker,
        message=f"Đã ghim mã {clean_ticker} vào danh mục theo dõi cá nhân.",
    )


@router.delete("/watchlist/{ticker}", response_model=WatchlistMutationResponse)
def unpin_watchlist_ticker(
    ticker: str,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> WatchlistMutationResponse:
    """Idempotently unpin a ticker from the authenticated user's watchlist."""
    clean_ticker = (ticker or "").strip().upper()
    db.execute(
        text(
            """
            DELETE FROM user_watchlist
            WHERE user_id = :user_id AND ticker = :ticker
            """
        ),
        {"user_id": int(current_user["id"]), "ticker": clean_ticker},
    )
    db.commit()
    return WatchlistMutationResponse(
        status="unpinned",
        ticker=clean_ticker,
        message=f"Đã gỡ mã {clean_ticker} khỏi danh mục theo dõi cá nhân.",
    )


# --------------------------------------------------------------------------- #
# 2. User Saved Forecasts & Self-Evaluation Journal
# --------------------------------------------------------------------------- #
@router.get("/saved-forecasts", response_model=SavedForecastListResponse)
def list_saved_forecasts(
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SavedForecastListResponse:
    """Return user's bookmarked forecast snapshots (auto-reconciling newly closed target dates)."""
    uid = int(current_user["id"])

    # Auto-reconcile any pending journal rows whose target_date now has an actual close in stock_ohlcv
    reconciled_res = db.execute(
        text(
            """
            UPDATE saved_forecasts AS sf
            SET actual_close  = o.close,
                abs_error     = ROUND(ABS(o.close - sf.predicted_close), 6),
                pct_error     = ROUND(ABS(o.close - sf.predicted_close) / NULLIF(o.close, 0) * 100.0, 6),
                reconciled_at = NOW()
            FROM stock_ohlcv AS o
            WHERE sf.user_id = :user_id
              AND sf.actual_close IS NULL
              AND o.ticker = sf.ticker
              AND o.trade_date = sf.target_date
            """
        ),
        {"user_id": uid},
    )
    if (reconciled_res.rowcount or 0) > 0:
        db.commit()

    rows = (
        db.execute(
            text(
                """
                SELECT
                    sf.id,
                    sf.user_id,
                    sf.ticker,
                    COALESCE(t.company_name, sf.ticker) AS company_name,
                    sf.trade_date,
                    sf.target_date,
                    sf.horizon_step,
                    sf.model_name,
                    sf.model_version,
                    sf.predicted_close,
                    sf.trend_label,
                    sf.expected_pct_change,
                    sf.personal_note,
                    sf.actual_close,
                    sf.abs_error,
                    sf.pct_error,
                    sf.created_at,
                    sf.reconciled_at
                FROM saved_forecasts sf
                LEFT JOIN tickers t ON t.ticker = sf.ticker
                WHERE sf.user_id = :user_id
                ORDER BY sf.created_at DESC, sf.id DESC
                """
            ),
            {"user_id": uid},
        )
        .mappings()
        .all()
    )

    items = [_format_saved_forecast_row(r) for r in rows]
    return SavedForecastListResponse(count=len(items), items=items)


@router.post(
    "/saved-forecasts",
    response_model=SavedForecastItem,
    status_code=status.HTTP_201_CREATED,
)
def create_saved_forecast(
    payload: CreateSavedForecastRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SavedForecastItem:
    """Save a forecast snapshot + note; immediately populate actual_close/errors if target_date closed."""
    uid = int(current_user["id"])

    if payload.prediction_id is not None:
        pred_row = (
            db.execute(
                text(
                    """
                    SELECT
                        ticker, trade_date, target_date, horizon_step,
                        model_name, model_version, predicted_close,
                        trend_label, expected_pct_change
                    FROM model_predictions
                    WHERE id = :pid
                    """
                ),
                {"pid": int(payload.prediction_id)},
            )
            .mappings()
            .first()
        )
        if pred_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Không tìm thấy bản ghi dự báo gốc (id={payload.prediction_id}).",
            )
        meta = get_ticker_metadata_or_404(db, str(pred_row["ticker"]))
        clean_ticker = meta["ticker"]
        trade_dt: date = pred_row["trade_date"]
        target_dt: date = pred_row["target_date"]
        horizon_step = int(pred_row["horizon_step"])
        model_name = str(pred_row["model_name"]).lower()
        model_version = str(pred_row["model_version"])
        predicted_close = round(float(pred_row["predicted_close"]), 6)
        expected_pct = round(float(pred_row["expected_pct_change"] or 0.0), 6)
        trend_label = (
            str(pred_row["trend_label"])
            if pred_row["trend_label"] in ("Tăng", "Giảm")
            else ("Tăng" if expected_pct >= 0.0 else "Giảm")
        )
    else:
        missing = [
            name
            for name, val in (
                ("ticker", payload.ticker),
                ("trade_date", payload.trade_date),
                ("target_date", payload.target_date),
                ("model_name", payload.model_name),
                ("predicted_close", payload.predicted_close),
            )
            if val is None
        ]
        if missing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Thiếu thông tin bắt buộc khi lưu dự báo: {', '.join(missing)}.",
            )
        meta = get_ticker_metadata_or_404(db, str(payload.ticker))
        clean_ticker = meta["ticker"]
        trade_dt = payload.trade_date  # type: ignore[assignment]
        target_dt = payload.target_date  # type: ignore[assignment]
        horizon_step = int(payload.horizon_step)
        model_name = str(payload.model_name).strip().lower()
        model_version = (payload.model_version or "v1").strip()
        predicted_close = round(float(payload.predicted_close), 6)  # type: ignore[arg-type]

        if payload.expected_pct_change is not None:
            expected_pct = round(float(payload.expected_pct_change), 6)
        else:
            ref_close = db.execute(
                text(
                    """
                    SELECT close FROM stock_ohlcv
                    WHERE ticker = :ticker AND trade_date = :trade_date
                    """
                ),
                {"ticker": clean_ticker, "trade_date": trade_dt},
            ).scalar()
            if ref_close is not None and float(ref_close) != 0.0:
                expected_pct = round(
                    ((predicted_close - float(ref_close)) / float(ref_close)) * 100.0,
                    6,
                )
            else:
                expected_pct = 0.0

        trend_label = (
            payload.trend_label
            if payload.trend_label in ("Tăng", "Giảm")
            else ("Tăng" if expected_pct >= 0.0 else "Giảm")
        )

    # Check if target_date already has a completed closing price in stock_ohlcv
    actual_close_db = db.execute(
        text(
            """
            SELECT close
            FROM stock_ohlcv
            WHERE ticker = :ticker AND trade_date = :target_date
            """
        ),
        {"ticker": clean_ticker, "target_date": target_dt},
    ).scalar()

    actual_val: float | None = None
    abs_err_val: float | None = None
    pct_err_val: float | None = None
    is_reconciled_now = False

    if actual_close_db is not None:
        actual_val = round(float(actual_close_db), 6)
        abs_err_val = round(abs(actual_val - predicted_close), 6)
        pct_err_val = (
            round((abs_err_val / actual_val) * 100.0, 6) if actual_val != 0.0 else None
        )
        is_reconciled_now = True

    inserted = (
        db.execute(
            text(
                """
                INSERT INTO saved_forecasts (
                    user_id, ticker, trade_date, target_date, horizon_step,
                    model_name, model_version, predicted_close, trend_label,
                    expected_pct_change, personal_note,
                    actual_close, abs_error, pct_error, reconciled_at
                )
                VALUES (
                    :user_id, :ticker, :trade_date, :target_date, :horizon_step,
                    :model_name, :model_version, :predicted_close, :trend_label,
                    :expected_pct_change, :personal_note,
                    :actual_close, :abs_error, :pct_error,
                    CASE WHEN :is_reconciled THEN NOW() ELSE NULL END
                )
                RETURNING
                    id, user_id, ticker, trade_date, target_date, horizon_step,
                    model_name, model_version, predicted_close, trend_label,
                    expected_pct_change, personal_note,
                    actual_close, abs_error, pct_error, created_at, reconciled_at
                """
            ),
            {
                "user_id": uid,
                "ticker": clean_ticker,
                "trade_date": trade_dt,
                "target_date": target_dt,
                "horizon_step": horizon_step,
                "model_name": model_name,
                "model_version": model_version,
                "predicted_close": predicted_close,
                "trend_label": trend_label,
                "expected_pct_change": expected_pct,
                "personal_note": payload.personal_note,
                "actual_close": actual_val,
                "abs_error": abs_err_val,
                "pct_error": pct_err_val,
                "is_reconciled": is_reconciled_now,
            },
        )
        .mappings()
        .one()
    )
    db.commit()

    enriched_row = {**dict(inserted), "company_name": meta["company_name"]}
    return _format_saved_forecast_row(enriched_row)


def _assert_saved_forecast_ownership(db: Session, entry_id: int, current_user_id: int) -> None:
    """Enforce strict `user_id` ownership check to prevent IDOR across user accounts."""
    owner_row = (
        db.execute(
            text("SELECT id, user_id FROM saved_forecasts WHERE id = :id"),
            {"id": entry_id},
        )
        .mappings()
        .first()
    )
    if owner_row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy bản ghi nhật ký dự báo.",
        )
    if int(owner_row["user_id"]) != int(current_user_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Bạn không có quyền chỉnh sửa hoặc xóa bản ghi nhật ký của người dùng khác.",
        )


@router.patch("/saved-forecasts/{entry_id}", response_model=SavedForecastItem)
def update_saved_forecast_note(
    entry_id: int,
    payload: UpdateSavedForecastNoteRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> SavedForecastItem:
    """Update `personal_note` on a bookmarked forecast after strict IDOR ownership verification."""
    uid = int(current_user["id"])
    _assert_saved_forecast_ownership(db, entry_id, uid)

    updated = (
        db.execute(
            text(
                """
                UPDATE saved_forecasts AS sf
                SET personal_note = :personal_note
                WHERE sf.id = :id AND sf.user_id = :user_id
                RETURNING
                    sf.id, sf.user_id, sf.ticker,
                    (SELECT company_name FROM tickers t WHERE t.ticker = sf.ticker) AS company_name,
                    sf.trade_date, sf.target_date, sf.horizon_step,
                    sf.model_name, sf.model_version, sf.predicted_close,
                    sf.trend_label, sf.expected_pct_change, sf.personal_note,
                    sf.actual_close, sf.abs_error, sf.pct_error,
                    sf.created_at, sf.reconciled_at
                """
            ),
            {
                "personal_note": payload.personal_note,
                "id": entry_id,
                "user_id": uid,
            },
        )
        .mappings()
        .one()
    )
    db.commit()
    row_dict = dict(updated)
    row_dict["company_name"] = row_dict.get("company_name") or row_dict["ticker"]
    return _format_saved_forecast_row(row_dict)


@router.delete("/saved-forecasts/{entry_id}", response_model=DeleteActionResponse)
def delete_saved_forecast(
    entry_id: int,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DeleteActionResponse:
    """Delete a bookmarked forecast entry after strict IDOR ownership verification."""
    uid = int(current_user["id"])
    _assert_saved_forecast_ownership(db, entry_id, uid)

    db.execute(
        text("DELETE FROM saved_forecasts WHERE id = :id AND user_id = :user_id"),
        {"id": entry_id, "user_id": uid},
    )
    db.commit()
    return DeleteActionResponse(
        id=entry_id,
        message="Đã xóa bản ghi nhật ký dự báo thành công.",
    )
