"""Automated Stage 2 verification tests for FastAPI REST Backend, JWT+bcrypt RBAC, and MLOps Ops."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from src.api.auth import create_access_token, decode_access_token
from src.api.database import web_engine
from src.api.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_api_never_imports_torch_tensorflow_streamlit_or_external_llm_sdks() -> None:
    code = (
        "import sys; import src.api.main; "
        "bad = [m for m in ('torch', 'tensorflow', 'streamlit', 'openai', 'anthropic') if m in sys.modules]; "
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_requirements_api_contains_required_packages_and_forbids_heavy_frameworks() -> None:
    req_path = PROJECT_ROOT / "requirements-api.txt"
    assert req_path.is_file()
    lines = [
        ln.strip().lower()
        for ln in req_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    joined = "\n".join(lines)
    for expected in (
        "fastapi",
        "uvicorn",
        "pydantic[email]",
        "pyjwt",
        "bcrypt",
        "sqlalchemy",
        "psycopg2-binary",
        "yfinance",
        "pandas",
        "numpy",
        "onnxruntime",
        "joblib",
        "xgboost",
        "scikit-learn",
        "psutil",
        "requests",
        "python-dotenv",
    ):
        assert expected in joined, f"Missing {expected} in requirements-api.txt"

    for forbidden in ("torch", "tensorflow", "streamlit"):
        assert not any(ln.startswith(forbidden) for ln in lines), f"Forbidden dependency found: {forbidden}"


def test_jwt_token_creation_and_24h_expiry() -> None:
    token, expires_in = create_access_token(
        user_id=42,
        email="demo@stockmlops.local",
        role="user",
    )
    assert expires_in == 86400
    decoded = decode_access_token(token)
    assert decoded["sub"] == "42"
    assert decoded["role"] == "user"
    assert decoded["exp"] - decoded["iat"] == 86400


def test_least_privilege_web_engine_blocks_analytical_and_ops_writes() -> None:
    with web_engine.connect() as conn:
        role_name = conn.execute(text("SELECT current_user")).scalar_one()
        assert role_name == (os.getenv("WEB_DB_USER") or "fastapi_web")

    # `fastapi_web` must NEVER be permitted to insert/delete analytical or pipeline_runs rows
    with pytest.raises(ProgrammingError):
        with web_engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO pipeline_runs (job_type, trigger_source, status, records_affected)
                    VALUES ('unauthorized_test', 'web', 'running', 0)
                    """
                )
            )


def test_end_to_end_public_user_and_admin_rbac_endpoints() -> None:
    client = TestClient(app)

    # 1. Health & Public Endpoints (Guest)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["database"] == "connected"
    assert r_health.json()["db_role"] == "fastapi_web"

    r_tickers = client.get("/api/market/tickers")
    assert r_tickers.status_code == 200
    tickers_payload = r_tickers.json()
    assert tickers_payload["count"] == 7
    aapl_card = next(t for t in tickers_payload["tickers"] if t["ticker"] == "AAPL")
    assert aapl_card["close"] is not None
    assert "xgboost" in aapl_card["t1_forecasts"]
    assert "lstm" in aapl_card["t1_forecasts"]

    r_ohlcv = client.get("/api/market/ohlcv/AAPL?timeframe=60D")
    assert r_ohlcv.status_code == 200
    ohlcv_data = r_ohlcv.json()
    assert ohlcv_data["count"] == 60
    assert ohlcv_data["candles"][0]["trade_date"] < ohlcv_data["candles"][-1]["trade_date"]
    assert ohlcv_data["candles"][-1]["rsi_14"] is not None

    r_fc = client.get("/api/forecasts/AAPL?model_version=v1&overlay_days=60&log_days=30")
    assert r_fc.status_code == 200
    fc = r_fc.json()
    assert len(fc["backtest_overlay"]) == 60
    steps_xgb = [x["horizon_step"] for x in fc["future_forecasts"] if x["model_name"] == "xgboost"]
    steps_lstm = [x["horizon_step"] for x in fc["future_forecasts"] if x["model_name"] == "lstm"]
    assert steps_xgb == [1, 2, 3, 4, 5]
    assert steps_lstm == [1, 2, 3, 4, 5]
    for item in fc["future_forecasts"]:
        assert item["is_primary"] is (item["horizon_step"] == 1)
        assert item["is_recursive"] is (item["horizon_step"] >= 2)
        assert item["trend_label"] in ("Tăng", "Giảm")
    for m_key in ("xgboost", "lstm"):
        lm = fc["live_metrics"][m_key]
        assert lm["reconciled_count"] >= 30
        assert isinstance(lm["mae"], float) and lm["mae"] > 0
        assert isinstance(lm["mape"], float) and lm["mape"] > 0
        assert isinstance(lm["directional_accuracy"], float) and 0.0 <= lm["directional_accuracy"] <= 100.0

    r_bench = client.get("/api/benchmarks?ticker=AAPL&model_version=v1")
    assert r_bench.status_code == 200
    bench = r_bench.json()
    assert len(bench["selected_ticker_metrics"]) == 2
    assert len(bench["cross_ticker_summary"]) == 2
    assert all(s["tickers_evaluated"] == 7 for s in bench["cross_ticker_summary"])

    # 2. Guest blocked from User & Admin endpoints (401)
    assert client.get("/api/user/watchlist").status_code == 401
    assert client.get("/api/admin/aiops").status_code == 401

    # 3. Demo User Login, Watchlist, Saved Forecasts + Auto-Reconciliation, and 403 on Admin
    demo_email = os.getenv("DEMO_USER_EMAIL", "demo@stockmlops.local")
    demo_pw = os.getenv("DEMO_USER_PASSWORD", "User@123456")
    r_user_login = client.post("/api/auth/login", json={"email": demo_email, "password": demo_pw})
    assert r_user_login.status_code == 200
    user_token = r_user_login.json()["access_token"]
    user_headers = {"Authorization": f"Bearer {user_token}"}

    assert client.get("/api/auth/me", headers=user_headers).status_code == 200
    assert client.get("/api/admin/aiops", headers=user_headers).status_code == 403
    assert client.get("/api/admin/users", headers=user_headers).status_code == 403
    assert client.post("/api/admin/ops/trigger", json={"job_type": "aiops_check"}, headers=user_headers).status_code == 403

    # Watchlist pin/unpin idempotency
    assert client.post("/api/user/watchlist/TSLA", headers=user_headers).status_code == 200
    assert client.post("/api/user/watchlist/TSLA", headers=user_headers).status_code == 200
    wl_tickers = [i["ticker"] for i in client.get("/api/user/watchlist", headers=user_headers).json()["items"]]
    assert "TSLA" in wl_tickers
    assert client.delete("/api/user/watchlist/TSLA", headers=user_headers).status_code == 200

    # Saved forecast on an already-closed historical session -> immediate auto-reconciliation!
    hist_point = fc["backtest_overlay"][-1]
    r_save = client.post(
        "/api/user/saved-forecasts",
        headers=user_headers,
        json={
            "ticker": "AAPL",
            "trade_date": ohlcv_data["candles"][-2]["trade_date"],
            "target_date": hist_point["target_date"],
            "horizon_step": 1,
            "model_name": "xgboost",
            "model_version": "v1",
            "predicted_close": hist_point["xgboost_predicted_close"],
            "personal_note": "Kiểm thử nhật ký tự đối soát",
        },
    )
    assert r_save.status_code == 201
    saved_entry = r_save.json()
    saved_id = saved_entry["id"]
    assert saved_entry["evaluation_status"] == "evaluated"
    assert saved_entry["actual_close"] is not None
    assert saved_entry["abs_error"] is not None

    r_patch = client.patch(
        f"/api/user/saved-forecasts/{saved_id}",
        headers=user_headers,
        json={"personal_note": "Ghi chú đã cập nhật"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["personal_note"] == "Ghi chú đã cập nhật"

    # 4. Admin Login, IDOR cross-user protection check, Account Lock/Unlock, AIOps & Ops Trigger
    admin_email = os.getenv("DEMO_ADMIN_EMAIL", "admin@stockmlops.local")
    admin_pw = os.getenv("DEMO_ADMIN_PASSWORD", "Admin@123456")
    r_admin_login = client.post("/api/auth/login", json={"email": admin_email, "password": admin_pw})
    assert r_admin_login.status_code == 200
    admin_body = r_admin_login.json()
    admin_token = admin_body["access_token"]
    admin_id = admin_body["user"]["id"]
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    # IDOR check: Admin user_id != Demo User user_id on /api/user/saved-forecasts/{saved_id} -> 403!
    assert (
        client.patch(
            f"/api/user/saved-forecasts/{saved_id}",
            headers=admin_headers,
            json={"personal_note": "Cross-user tamper attempt"},
        ).status_code
        == 403
    )
    assert client.delete(f"/api/user/saved-forecasts/{saved_id}", headers=admin_headers).status_code == 403
    # Owner deletes cleanly
    assert client.delete(f"/api/user/saved-forecasts/{saved_id}", headers=user_headers).status_code == 200

    # Admin self-lock prevention -> 400
    assert client.patch(f"/api/admin/users/{admin_id}/lock", headers=admin_headers).status_code == 400

    # Lock demo user -> verify 403 on login and existing JWT -> unlock cleanly
    demo_uid = r_user_login.json()["user"]["id"]
    try:
        r_lock = client.patch(
            f"/api/admin/users/{demo_uid}/lock",
            headers=admin_headers,
            json={"is_locked": True},
        )
        assert r_lock.status_code == 200
        assert r_lock.json()["user"]["is_locked"] is True

        r_locked_login = client.post("/api/auth/login", json={"email": demo_email, "password": demo_pw})
        assert r_locked_login.status_code == 403
        assert "khóa" in r_locked_login.json()["detail"].lower()

        assert client.get("/api/user/watchlist", headers=user_headers).status_code == 403
    finally:
        r_unlock = client.patch(
            f"/api/admin/users/{demo_uid}/lock",
            headers=admin_headers,
            json={"is_locked": False},
        )
        assert r_unlock.status_code == 200
        assert r_unlock.json()["user"]["is_locked"] is False

    # Admin AIOps, Users, Ops Runs & Background Subprocess Trigger (`aiops_check`)
    r_aiops = client.get("/api/admin/aiops?limit=50", headers=admin_headers)
    assert r_aiops.status_code == 200
    assert r_aiops.json()["summary"]["total_samples"] >= 1

    r_users = client.get("/api/admin/users", headers=admin_headers)
    assert r_users.status_code == 200
    assert r_users.json()["count"] >= 2

    r_trig = client.post(
        "/api/admin/ops/trigger",
        headers=admin_headers,
        json={"job_type": "aiops_check"},
    )
    assert r_trig.status_code == 202
    trig_info = r_trig.json()
    run_id = trig_info["run_id"]
    assert trig_info["trigger_source"] == "admin_manual"
    assert trig_info["triggered_by_user_id"] == admin_id

    # Immediate duplicate trigger while running must return 409 Conflict
    r_dup = client.post(
        "/api/admin/ops/trigger",
        headers=admin_headers,
        json={"job_type": "aiops_check"},
    )
    assert r_dup.status_code == 409

    # Poll `/api/admin/ops/runs` briefly until the background `aiops_check` subprocess completes
    final_run = None
    for _ in range(30):
        runs = client.get("/api/admin/ops/runs?limit=10", headers=admin_headers).json()["runs"]
        matched = next((r for r in runs if r["id"] == run_id), None)
        if matched and matched["status"] in ("success", "failed"):
            final_run = matched
            break
        time.sleep(0.5)

    assert final_run is not None, "Background aiops_check subprocess did not finish within 15s"
    assert final_run["status"] == "success", final_run
    assert final_run["trigger_source"] == "admin_manual"
    assert final_run["triggered_by_user_id"] == admin_id
