"""Pydantic v2 request and response schemas for the v4 FastAPI REST backend."""

from __future__ import annotations

from datetime import date, datetime
from typing import Annotated, Any, Literal

from email_validator import EmailNotValidError, validate_email
from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _validate_app_email(value: str) -> str:
    """Validate email syntax via email-validator while permitting internal `.local` demo domains."""
    cleaned = (value or "").strip().lower()
    if "@" not in cleaned:
        raise ValueError("Địa chỉ email không hợp lệ.")

    local_part, domain_part = cleaned.rsplit("@", 1)
    if not local_part or not domain_part:
        raise ValueError("Địa chỉ email không hợp lệ.")

    probe = (
        f"{local_part}@{domain_part[:-6]}.example.com"
        if domain_part.endswith(".local") and len(domain_part) > 6
        else cleaned
    )
    try:
        validate_email(probe, check_deliverability=False)
    except EmailNotValidError as exc:
        raise ValueError("Địa chỉ email không đúng định dạng.") from exc
    return cleaned


AppEmailStr = Annotated[str, AfterValidator(_validate_app_email)]


def model_display_name(model_name: str) -> str:
    """Human-readable display name for UI rendering (never raw internal slug)."""
    lowered = (model_name or "").strip().lower()
    if lowered == "xgboost":
        return "XGBoost"
    if lowered == "lstm":
        return "LSTM (ONNX)"
    return model_name


# --------------------------------------------------------------------------- #
# 1. Health
# --------------------------------------------------------------------------- #
class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    database: str
    db_role: str
    timestamp: datetime


# --------------------------------------------------------------------------- #
# 2. Auth & User Profile
# --------------------------------------------------------------------------- #
class RegisterRequest(BaseModel):
    email: AppEmailStr
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str | None = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    email: AppEmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserProfile(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: AppEmailStr
    full_name: str
    role: Literal["user", "admin"]
    is_locked: bool
    created_at: datetime
    last_login_at: datetime | None = None


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserProfile


# --------------------------------------------------------------------------- #
# 3. Market & Technical Indicators
# --------------------------------------------------------------------------- #
class T1ModelForecastSummary(BaseModel):
    model_name: str
    display_name: str
    model_version: str
    trade_date: date
    target_date: date
    horizon_step: int = 1
    predicted_close: float
    expected_pct_change: float
    trend_label: Literal["Tăng", "Giảm"]


class MarketTickerItem(BaseModel):
    ticker: str
    company_name: str
    market: str
    sector: str
    currency: str
    latest_trade_date: date | None = None
    close: float | None = None
    prev_close: float | None = None
    daily_change: float | None = None
    daily_change_pct: float | None = None
    volume: int | None = None
    t1_forecasts: dict[str, T1ModelForecastSummary] = Field(default_factory=dict)


class MarketTickersResponse(BaseModel):
    count: int
    tickers: list[MarketTickerItem]


class OhlcvIndicatorCandle(BaseModel):
    trade_date: date
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int
    sma_20: float | None = None
    ema_12: float | None = None
    ema_26: float | None = None
    rsi_14: float | None = None
    macd: float | None = None
    macd_signal: float | None = None
    bb_upper: float | None = None
    bb_lower: float | None = None
    return_1d: float | None = None
    return_5d: float | None = None
    volume_change: float | None = None


class MarketOhlcvResponse(BaseModel):
    ticker: str
    company_name: str
    market: str
    sector: str
    currency: str
    timeframe: str
    count: int
    candles: list[OhlcvIndicatorCandle]


# --------------------------------------------------------------------------- #
# 4. Forecasts (Overlay + T+1..T+5 Multi-Horizon + Reconciled Log + Live Metrics)
# --------------------------------------------------------------------------- #
class BacktestOverlayPoint(BaseModel):
    target_date: date
    actual_close: float
    xgboost_predicted_close: float | None = None
    lstm_predicted_close: float | None = None
    xgboost_abs_error: float | None = None
    lstm_abs_error: float | None = None
    xgboost_pct_error: float | None = None
    lstm_pct_error: float | None = None


class FutureHorizonForecastItem(BaseModel):
    id: int
    ticker: str
    model_name: str
    display_name: str
    model_version: str
    trade_date: date
    target_date: date
    horizon_step: int
    horizon_label: str
    is_primary: bool
    is_recursive: bool
    uncertainty_note: str
    reference_close: float | None = None
    predicted_close: float
    expected_pct_change: float
    trend_label: Literal["Tăng", "Giảm"]


class RecentPredictionLogItem(BaseModel):
    id: int
    ticker: str
    trade_date: date
    target_date: date
    horizon_step: int
    model_name: str
    display_name: str
    model_version: str
    predicted_close: float
    expected_pct_change: float
    trend_label: Literal["Tăng", "Giảm"]
    actual_close: float | None = None
    abs_error: float | None = None
    pct_error: float | None = None
    evaluation_status: Literal["pending", "evaluated"]
    evaluation_status_label: str


class LiveModelMetricSummary(BaseModel):
    model_name: str
    display_name: str
    rmse: float
    mae: float
    mape: float
    directional_accuracy: float
    reconciled_count: int


class TickerForecastsResponse(BaseModel):
    ticker: str
    company_name: str
    market: str
    sector: str
    currency: str
    model_version: str
    latest_trade_date: date | None = None
    latest_close: float | None = None
    overlay_days: int
    log_days: int
    backtest_overlay: list[BacktestOverlayPoint]
    future_forecasts: list[FutureHorizonForecastItem]
    recent_log: list[RecentPredictionLogItem]
    live_metrics: dict[str, LiveModelMetricSummary]


# --------------------------------------------------------------------------- #
# 5. Offline Benchmarks (Chronological Out-of-Sample Test Split)
# --------------------------------------------------------------------------- #
class BenchmarkMetricRow(BaseModel):
    ticker: str
    company_name: str
    model_name: str
    display_name: str
    model_version: str
    split_type: str
    rmse: float
    mae: float
    mape: float
    directional_accuracy: float
    evaluated_at: datetime


class CrossTickerModelSummary(BaseModel):
    model_name: str
    display_name: str
    tickers_evaluated: int
    avg_rmse: float
    avg_mae: float
    avg_mape: float
    avg_directional_accuracy: float
    rmse_wins: int
    mae_wins: int
    directional_accuracy_wins: int


class BenchmarksResponse(BaseModel):
    ticker: str
    company_name: str
    model_version: str
    split_type: str
    selected_ticker_metrics: list[BenchmarkMetricRow]
    cross_ticker_summary: list[CrossTickerModelSummary]
    all_tickers_metrics: list[BenchmarkMetricRow]


# --------------------------------------------------------------------------- #
# 6. Authenticated User: Watchlist & Saved Forecasts Journal
# --------------------------------------------------------------------------- #
class WatchlistItem(MarketTickerItem):
    pinned_at: datetime


class WatchlistResponse(BaseModel):
    count: int
    items: list[WatchlistItem]


class WatchlistMutationResponse(BaseModel):
    status: Literal["pinned", "unpinned"]
    ticker: str
    message: str


class CreateSavedForecastRequest(BaseModel):
    prediction_id: int | None = None
    ticker: str | None = None
    trade_date: date | None = None
    target_date: date | None = None
    horizon_step: int = Field(default=1, ge=1, le=5)
    model_name: str | None = None
    model_version: str = "v1"
    predicted_close: float | None = Field(default=None, gt=0)
    trend_label: Literal["Tăng", "Giảm"] | None = None
    expected_pct_change: float | None = None
    personal_note: str | None = Field(default=None, max_length=2000)


class UpdateSavedForecastNoteRequest(BaseModel):
    personal_note: str | None = Field(default=None, max_length=2000)


class SavedForecastItem(BaseModel):
    id: int
    user_id: int
    ticker: str
    company_name: str
    trade_date: date
    target_date: date
    horizon_step: int
    horizon_label: str
    model_name: str
    display_name: str
    model_version: str
    predicted_close: float
    trend_label: Literal["Tăng", "Giảm"]
    expected_pct_change: float
    personal_note: str | None = None
    actual_close: float | None = None
    abs_error: float | None = None
    pct_error: float | None = None
    evaluation_status: Literal["pending", "evaluated"]
    evaluation_status_label: str
    created_at: datetime
    reconciled_at: datetime | None = None


class SavedForecastListResponse(BaseModel):
    count: int
    items: list[SavedForecastItem]


class DeleteActionResponse(BaseModel):
    status: str = "deleted"
    id: int
    message: str


# --------------------------------------------------------------------------- #
# 7. Admin: AIOps Telemetry, User Management & MLOps Operations
# --------------------------------------------------------------------------- #
class AiopsTelemetryPoint(BaseModel):
    id: int
    recorded_at: datetime
    cpu_percent: float
    ram_percent: float
    disk_percent: float
    db_active_connections: int
    db_long_queries: int
    db_locks: int
    db_cache_hit_ratio: float | None = None
    db_size_mb: float | None = None
    anomaly_score: float
    is_anomaly: bool
    diagnostic_summary: str | None = None
    alert_sent: bool


class AiopsSummaryStats(BaseModel):
    system_status: str
    total_samples: int
    anomaly_count: int
    anomaly_rate_pct: float
    alerts_sent_count: int
    anomalies_last_24h: int
    avg_cpu_percent: float
    avg_ram_percent: float
    avg_disk_percent: float
    max_anomaly_score: float


class AdminAiopsResponse(BaseModel):
    latest: AiopsTelemetryPoint | None = None
    summary: AiopsSummaryStats
    time_series: list[AiopsTelemetryPoint]


class AdminUsersListResponse(BaseModel):
    count: int
    users: list[UserProfile]


class LockUserRequest(BaseModel):
    is_locked: bool | None = None


class LockUserResponse(BaseModel):
    message: str
    user: UserProfile


JobTypeLiteral = Literal["etl_daily", "batch_inference", "aiops_check", "aiops_simulate"]


class PipelineRunItem(BaseModel):
    id: int
    job_type: str
    trigger_source: str
    triggered_by_user_id: int | None = None
    triggered_by_email: str | None = None
    status: Literal["running", "success", "failed"]
    started_at: datetime
    finished_at: datetime | None = None
    duration_seconds: float | None = None
    records_affected: int
    summary_message: str | None = None


class AdminOpsRunsResponse(BaseModel):
    count: int
    active_jobs: list[str] = Field(default_factory=list)
    runs: list[PipelineRunItem]


class OpsTriggerRequest(BaseModel):
    job_type: JobTypeLiteral


class OpsTriggerResponse(BaseModel):
    run_id: int
    job_type: JobTypeLiteral
    trigger_source: str
    triggered_by_user_id: int
    status: str
    command: str
    message: str
    started_at: datetime
