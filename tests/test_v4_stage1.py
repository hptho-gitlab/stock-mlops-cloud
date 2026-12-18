"""Unit tests for Stage 1 (v4): migration helpers, trend badges, and T+1..T+5 recursive inference."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

from src.db import get_database_url
from src.db.migrate import DEFAULT_MIGRATION_SQL, hash_password, verify_password
from src.features.model_features import FEATURE_COLUMNS, LOOKBACK_WINDOW
from src.inference.predict import (
    MODEL_LSTM,
    MODEL_XGBOOST,
    TREND_DOWN,
    TREND_UP,
    TickerArtifacts,
    _recursive_roll_forward_for_model,
    compute_trend_fields,
    next_weekday,
)
from src.training.dataset import prepare_ticker_dataset
from tests.test_training_dataset import _make_synthetic_merged_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _DummyXGB:
    def __init__(self, fixed_return: float) -> None:
        self.fixed_return = fixed_return

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(shape=(len(X),), fill_value=self.fixed_return, dtype=np.float32)


class _DummyONNXInputOutput:
    def __init__(self, name: str) -> None:
        self.name = name


class _DummyONNXSession:
    def __init__(self, fixed_return: float) -> None:
        self.fixed_return = fixed_return

    def get_inputs(self) -> list[_DummyONNXInputOutput]:
        return [_DummyONNXInputOutput("input")]

    def get_outputs(self) -> list[_DummyONNXInputOutput]:
        return [_DummyONNXInputOutput("output")]

    def run(self, output_names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        batch = feed["input"].shape[0]
        return [np.full(shape=(batch, 1), fill_value=self.fixed_return, dtype=np.float32)]


def test_migration_sql_exists_and_contains_required_v4_objects() -> None:
    assert DEFAULT_MIGRATION_SQL.is_file()
    sql = DEFAULT_MIGRATION_SQL.read_text(encoding="utf-8")
    for token in (
        "CREATE TABLE IF NOT EXISTS tickers",
        "horizon_step",
        "expected_pct_change",
        "trend_label",
        "UNIQUE (ticker, trade_date, target_date, horizon_step, model_name, model_version)",
        "CREATE TABLE IF NOT EXISTS users",
        "CREATE TABLE IF NOT EXISTS user_watchlist",
        "CREATE TABLE IF NOT EXISTS saved_forecasts",
        "CREATE TABLE IF NOT EXISTS pipeline_runs",
        "fastapi_web",
        "pipeline_rw",
    ):
        assert token in sql, f"Missing expected SQL token: {token}"


def test_bcrypt_password_hashing_and_verification() -> None:
    hashed = hash_password("Admin@123456")
    assert hashed.startswith("$2")
    assert hashed != "Admin@123456"
    assert verify_password("Admin@123456", hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_web_role_database_url_uses_least_privilege_credentials(monkeypatch) -> None:
    monkeypatch.setenv("POSTGRES_HOST", "localhost")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_DB", "stock_mlops")
    monkeypatch.setenv("DB_HOST", "")
    monkeypatch.setenv("WEB_DB_USER", "fastapi_web")
    monkeypatch.setenv("WEB_DB_PASSWORD", "web_secret")

    assert get_database_url(role="web") == (
        "postgresql+psycopg2://fastapi_web:web_secret@localhost:5432/stock_mlops"
    )


def test_compute_trend_fields_vietnamese_labels() -> None:
    pct_up, label_up = compute_trend_fields(105.0, 100.0)
    assert pct_up == 5.0
    assert label_up == TREND_UP == "Tăng"

    pct_flat, label_flat = compute_trend_fields(100.0, 100.0)
    assert pct_flat == 0.0
    assert label_flat == TREND_UP

    pct_down, label_down = compute_trend_fields(97.5, 100.0)
    assert pct_down == -2.5
    assert label_down == TREND_DOWN == "Giảm"


def test_recursive_roll_forward_produces_t2_to_t5_without_mutating_input() -> None:
    df = _make_synthetic_merged_df(160)
    ds = prepare_ticker_dataset(df, ticker="AAPL", lookback_window=LOOKBACK_WINDOW)
    original_copy = df.copy(deep=True)

    onnx_sess = _DummyONNXSession(fixed_return=-0.01)
    artifacts = TickerArtifacts(
        ticker="AAPL",
        version="v1",
        feature_columns=list(FEATURE_COLUMNS),
        lookback_window=LOOKBACK_WINDOW,
        scaler=ds.scaler,
        xgb_model=_DummyXGB(fixed_return=0.02),
        onnx_session=onnx_sess,  # type: ignore[arg-type]
        onnx_input_name="input",
        onnx_output_name="output",
    )

    anchor_dt = df["trade_date"].iloc[-1]
    anchor_close = float(df["close"].iloc[-1])
    step1_dt = next_weekday(anchor_dt)
    step1_xgb_close = anchor_close * 1.02
    step1_lstm_close = anchor_close * 0.99

    from datetime import datetime, timezone

    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    xgb_rows = _recursive_roll_forward_for_model(
        base_ohlcv_df=df,
        artifacts=artifacts,
        model_name=MODEL_XGBOOST,
        anchor_date=anchor_dt,
        anchor_actual_close=anchor_close,
        step1_target_date=step1_dt,
        step1_predicted_close=step1_xgb_close,
        max_horizon=5,
        actual_closes_lookup={},
        created_at=now_utc,
    )
    lstm_rows = _recursive_roll_forward_for_model(
        base_ohlcv_df=df,
        artifacts=artifacts,
        model_name=MODEL_LSTM,
        anchor_date=anchor_dt,
        anchor_actual_close=anchor_close,
        step1_target_date=step1_dt,
        step1_predicted_close=step1_lstm_close,
        max_horizon=5,
        actual_closes_lookup={},
        created_at=now_utc,
    )

    # Input DataFrame must never be mutated
    assert len(df) == len(original_copy)
    assert df["trade_date"].tolist() == original_copy["trade_date"].tolist()

    assert [r["horizon_step"] for r in xgb_rows] == [2, 3, 4, 5]
    assert [r["horizon_step"] for r in lstm_rows] == [2, 3, 4, 5]
    assert all(r["trade_date"] == anchor_dt for r in xgb_rows + lstm_rows)
    assert all(r["target_date"].weekday() < 5 for r in xgb_rows + lstm_rows)
    assert all(r["trend_label"] == "Tăng" and r["expected_pct_change"] > 0 for r in xgb_rows)
    assert all(r["trend_label"] == "Giảm" and r["expected_pct_change"] < 0 for r in lstm_rows)


def test_stage1_modules_never_import_torch_or_tensorflow() -> None:
    code = (
        "import sys; import src.db, src.db.migrate, src.inference.predict; "
        "bad = [m for m in ('torch', 'tensorflow') if m in sys.modules]; "
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
