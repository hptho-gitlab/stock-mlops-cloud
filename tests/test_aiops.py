"""Unit tests for the AIOps monitor (no DB, no network)."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.aiops import monitor

ANCHOR = {
    "cpu_percent": 8.0,
    "ram_percent": 55.0,
    "disk_percent": 60.0,
    "db_active_connections": 5.0,
    "db_long_queries": 0.0,
    "db_locks": 0.0,
    "db_cache_hit_ratio": 99.5,
}
SPIKE = {
    **ANCHOR,
    "cpu_percent": 96.0,
    "ram_percent": 94.0,
    "db_active_connections": 90.0,
    "db_long_queries": 5.0,
    "db_locks": 3.0,
}


@pytest.fixture(scope="module")
def artifact():
    baseline = monitor.generate_baseline_samples(ANCHOR)
    return monitor.train_isolation_forest(baseline)


def test_extract_features_order_and_shape():
    df = monitor.extract_features({**ANCHOR, "db_size_mb": 12.3})
    assert list(df.columns) == monitor.FEATURE_COLUMNS
    assert df.shape == (1, len(monitor.FEATURE_COLUMNS))
    assert df.iloc[0]["cpu_percent"] == 8.0
    assert monitor.extract_features([ANCHOR, SPIKE]).shape[0] == 2


def test_baseline_samples_are_valid_and_reproducible():
    a = monitor.generate_baseline_samples(ANCHOR)
    b = monitor.generate_baseline_samples(ANCHOR)
    assert len(a) == monitor.N_BASELINE_SAMPLES
    pd.testing.assert_frame_equal(a, b)
    assert a[["cpu_percent", "ram_percent", "disk_percent"]].max().max() <= 100
    assert (a[["db_active_connections", "db_long_queries", "db_locks"]] >= 0).all().all()


def test_isolation_forest_normal_vs_spike(artifact):
    n_score, n_flag = monitor.score_sample(artifact, ANCHOR)
    s_score, s_flag = monitor.score_sample(artifact, SPIKE)
    assert n_flag is False and n_score < 0
    assert s_flag is True and s_score > 0
    assert s_score > n_score


def test_artifact_roundtrip(tmp_path, artifact):
    path = monitor.save_artifact(artifact, tmp_path / "aiops" / "if.joblib")
    loaded = monitor.load_artifact(path)
    assert monitor.score_sample(loaded, SPIKE) == monitor.score_sample(artifact, SPIKE)
    with pytest.raises(FileNotFoundError):
        monitor.load_artifact(tmp_path / "missing.joblib")


def test_diagnostic_summary_healthy_and_spike(artifact):
    healthy = monitor.build_diagnostic_summary(artifact, ANCHOR, False, -0.1)
    assert healthy.startswith("Healthy")
    spiked = monitor.build_diagnostic_summary(artifact, SPIKE, True, 0.2)
    assert spiked.startswith("Anomaly")
    assert "CPU 96.0%" in spiked and "RAM 94.0%" in spiked and "DB connections 90" in spiked


def test_telegram_message_format(artifact):
    offenders = monitor.find_offenders(artifact, SPIKE)
    msg = monitor.format_alert_message(
        SPIKE, 0.2345, "Anomaly: cpu_percent spike", offenders, simulated=True
    )
    assert "AIOps Anomaly Alert" in msg and "SIMULATED" in msg
    assert "`0.234`" in msg or "`0.235`" in msg
    assert "CPU: `96.0%`" in msg and "DB connections: `90`" in msg
    assert "cpu\\_percent" in msg  # underscores escaped for Telegram Markdown


def test_send_telegram_payload_and_status():
    ok = MagicMock(status_code=200)
    with patch.object(monitor.requests, "post", return_value=ok) as post:
        assert monitor.send_telegram_alert("hello", "123456:" + "A" * 30, "42") is True
    url = post.call_args.args[0]
    assert url == "https://api.telegram.org/bot123456:" + "A" * 30 + "/sendMessage"
    assert post.call_args.kwargs["json"] == {
        "chat_id": "42", "text": "hello", "parse_mode": "Markdown"
    }

    bad = MagicMock(status_code=400)
    bad.json.return_value = {"description": "chat not found"}
    with patch.object(monitor.requests, "post", return_value=bad):
        assert monitor.send_telegram_alert("hello", "123456:" + "A" * 30, "42") is False


def test_send_telegram_network_error_does_not_leak_token(caplog):
    token = "123456:" + "A" * 30
    err = monitor.requests.ConnectionError(f"https://api.telegram.org/bot{token}/sendMessage")
    with patch.object(monitor.requests, "post", side_effect=err):
        assert monitor.send_telegram_alert("x", token, "42") is False
    assert token not in caplog.text


@pytest.mark.parametrize(
    "token,chat",
    [("", ""), ("your_bot_token_here", "your_chat_id"), (None, None)],
)
def test_missing_or_placeholder_telegram_config(monkeypatch, caplog, token, chat):
    for key, val in (("TELEGRAM_BOT_TOKEN", token), ("TELEGRAM_CHAT_ID", chat)):
        if val is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, val)
    assert monitor.load_telegram_config() == (None, None)
    assert "Telegram alerts are disabled" in caplog.text
    with patch.object(monitor.requests, "post") as post:
        assert monitor.send_telegram_alert("x", None, None) is False
        post.assert_not_called()
