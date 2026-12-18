"""Offline AIOps monitor: telemetry collector, Isolation Forest detector, Telegram alerter.

100% local, in-house ML (scikit-learn IsolationForest). No external hosted AI / text
generation API is used; the only outbound call is the structured Telegram alert.

Usage:
    python -m src.aiops.monitor --train-baseline    # fit + save IF model, seed healthy rows
    python -m src.aiops.monitor                     # single live check (score, persist, alert)
    python -m src.aiops.monitor --simulate-anomaly  # inject synthetic spike end-to-end

Score convention: ``anomaly_score = -IsolationForest.decision_function(x)``. Higher means
more anomalous; ``anomaly_score > 0`` <=> ``is_anomaly`` (sklearn ``predict == -1``).
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import psutil
import requests
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.db import get_engine  # also loads .env

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("aiops.monitor")

MODEL_PATH = Path("models/aiops/isolation_forest.joblib")
TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"
TELEGRAM_TIMEOUT_S = 15

# Features fed to the Isolation Forest (order matters, stored in the artifact).
FEATURE_COLUMNS: list[str] = [
    "cpu_percent",
    "ram_percent",
    "disk_percent",
    "db_active_connections",
    "db_long_queries",
    "db_locks",
    "db_cache_hit_ratio",
]

# Human labels / units for diagnostics (no underscores -> safe in Telegram Markdown).
FEATURE_LABELS: dict[str, str] = {
    "cpu_percent": "CPU",
    "ram_percent": "RAM",
    "disk_percent": "Disk",
    "db_active_connections": "DB connections",
    "db_long_queries": "DB long queries",
    "db_locks": "DB waiting locks",
    "db_cache_hit_ratio": "DB cache hit",
}
FEATURE_UNITS: dict[str, str] = {
    "cpu_percent": "%",
    "ram_percent": "%",
    "disk_percent": "%",
    "db_active_connections": "",
    "db_long_queries": "",
    "db_locks": "",
    "db_cache_hit_ratio": "%",
}

# Baseline synthetic-noise std per feature (healthy jitter around the idle anchor), which
# also serves as the floor for z-score diagnostics.
BASELINE_NOISE_STD: dict[str, float] = {
    "cpu_percent": 4.0,
    "ram_percent": 2.5,
    "disk_percent": 0.5,
    "db_active_connections": 1.5,
    "db_long_queries": 0.3,
    "db_locks": 0.3,
    "db_cache_hit_ratio": 0.4,
}

# Hard rule thresholds used by the rule-based diagnostic summary.
RULE_THRESHOLDS: dict[str, float] = {
    "cpu_percent": 85.0,
    "ram_percent": 85.0,
    "disk_percent": 90.0,
    "db_active_connections": 80.0,
    "db_long_queries": 3.0,
    "db_locks": 5.0,
}
Z_THRESHOLD = 3.0
LONG_QUERY_SECONDS = 30

N_BASELINE_SAMPLES = 100
N_BASELINE_DB_ROWS = 5
CONTAMINATION = 0.05
RANDOM_STATE = 42

# Idempotent additive migration (also mirrored in sql/init.sql for fresh installs).
SCHEMA_MIGRATION = """
ALTER TABLE aiops_telemetry ADD COLUMN IF NOT EXISTS db_cache_hit_ratio NUMERIC;
ALTER TABLE aiops_telemetry ADD COLUMN IF NOT EXISTS db_size_mb NUMERIC;
ALTER TABLE aiops_telemetry ADD COLUMN IF NOT EXISTS diagnostic_summary TEXT;
ALTER TABLE aiops_telemetry ADD COLUMN IF NOT EXISTS alert_sent BOOLEAN NOT NULL DEFAULT FALSE;
"""


# --------------------------------------------------------------------------- #
# Configuration / schema
# --------------------------------------------------------------------------- #
def load_telegram_config() -> tuple[str | None, str | None]:
    """Return (token, chat_id) from the environment, or None for each missing/placeholder value."""
    token = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat_id = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()

    token_ok = bool(re.fullmatch(r"\d{6,}:[A-Za-z0-9_-]{20,}", token))
    chat_ok = bool(chat_id) and not re.search(
        r"your|placeholder|changeme|xxx|<|>", chat_id, re.IGNORECASE
    )
    if not token_ok:
        logger.warning(
            "TELEGRAM_BOT_TOKEN is missing or a placeholder; Telegram alerts are disabled."
        )
    if not chat_ok:
        logger.warning(
            "TELEGRAM_CHAT_ID is missing or a placeholder; Telegram alerts are disabled."
        )
    return (token if token_ok else None, chat_id if chat_ok else None)


def ensure_schema(engine: Engine) -> None:
    """Add the Stage 4 diagnostic columns to aiops_telemetry if they do not exist yet."""
    required_cols = {"db_cache_hit_ratio", "db_size_mb", "diagnostic_summary", "alert_sent"}
    with engine.connect() as conn:
        existing = {
            row[0]
            for row in conn.execute(
                text(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'aiops_telemetry'
                    """
                )
            ).fetchall()
        }
    if required_cols.issubset(existing):
        return

    with engine.begin() as conn:
        for stmt in filter(None, (s.strip() for s in SCHEMA_MIGRATION.split(";"))):
            conn.execute(text(stmt))


# --------------------------------------------------------------------------- #
# Telemetry collection
# --------------------------------------------------------------------------- #
def collect_host_metrics(cpu_interval: float = 1.0) -> dict[str, float]:
    """Sample host CPU / RAM / disk utilisation via psutil."""
    disk_root = os.path.abspath(os.sep)
    return {
        "cpu_percent": float(psutil.cpu_percent(interval=cpu_interval)),
        "ram_percent": float(psutil.virtual_memory().percent),
        "disk_percent": float(psutil.disk_usage(disk_root).percent),
    }


def collect_db_metrics(engine: Engine) -> dict[str, float]:
    """Read PostgreSQL health from pg_stat_activity / pg_locks / pg_stat_database."""
    with engine.connect() as conn:
        activity = conn.execute(
            text(
                """
                SELECT
                    COUNT(*) AS connections,
                    COUNT(*) FILTER (
                        WHERE state = 'active'
                          AND now() - query_start > make_interval(secs => :long_s)
                    ) AS long_queries
                FROM pg_stat_activity
                WHERE datname = current_database()
                  AND backend_type = 'client backend'
                  AND pid <> pg_backend_pid()
                """
            ),
            {"long_s": LONG_QUERY_SECONDS},
        ).one()
        locks = conn.execute(
            text("SELECT COUNT(*) FROM pg_locks WHERE NOT granted")
        ).scalar_one()
        stats = conn.execute(
            text(
                """
                SELECT blks_hit, blks_read, pg_database_size(datname) AS size_bytes
                FROM pg_stat_database
                WHERE datname = current_database()
                """
            )
        ).one()

    hit, read = float(stats.blks_hit or 0), float(stats.blks_read or 0)
    hit_ratio = 100.0 * hit / (hit + read) if (hit + read) > 0 else 100.0
    return {
        "db_active_connections": float(activity.connections),
        "db_long_queries": float(activity.long_queries),
        "db_locks": float(locks),
        "db_cache_hit_ratio": round(hit_ratio, 3),
        "db_size_mb": round(float(stats.size_bytes) / (1024 * 1024), 2),
    }


def collect_metrics(engine: Engine, cpu_interval: float = 1.0) -> dict[str, float]:
    """Collect one full telemetry sample (host + PostgreSQL)."""
    return {**collect_host_metrics(cpu_interval), **collect_db_metrics(engine)}


def extract_features(samples: dict[str, Any] | list[dict[str, Any]]) -> pd.DataFrame:
    """Project telemetry dict(s) onto the ordered Isolation Forest feature matrix."""
    rows = [samples] if isinstance(samples, dict) else list(samples)
    return pd.DataFrame(
        [[float(r[c]) for c in FEATURE_COLUMNS] for r in rows], columns=FEATURE_COLUMNS
    )


# --------------------------------------------------------------------------- #
# Isolation Forest
# --------------------------------------------------------------------------- #
def generate_baseline_samples(
    anchor: dict[str, float], n: int = N_BASELINE_SAMPLES, seed: int = RANDOM_STATE
) -> pd.DataFrame:
    """Healthy baseline: gaussian jitter around the current idle anchor, clipped to valid ranges."""
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {}
    for col in FEATURE_COLUMNS:
        vals = rng.normal(anchor[col], BASELINE_NOISE_STD[col], size=n)
        if col.endswith("_percent") or col == "db_cache_hit_ratio":
            vals = np.clip(vals, 0.0, 100.0)
        else:  # counters
            vals = np.clip(np.round(vals), 0.0, None)
        data[col] = vals
    return pd.DataFrame(data, columns=FEATURE_COLUMNS)


def train_isolation_forest(baseline: pd.DataFrame) -> dict[str, Any]:
    """Fit the Isolation Forest on healthy baseline data and return the artifact dict."""
    from sklearn.ensemble import IsolationForest
    import sklearn

    model = IsolationForest(contamination=CONTAMINATION, random_state=RANDOM_STATE)
    model.fit(baseline[FEATURE_COLUMNS])
    return {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "baseline_mean": baseline[FEATURE_COLUMNS].mean().to_dict(),
        "baseline_std": baseline[FEATURE_COLUMNS].std(ddof=0).to_dict(),
        "n_samples": int(len(baseline)),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
    }


def save_artifact(artifact: dict[str, Any], path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    return path


def load_artifact(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Isolation Forest artifact not found at {path}. "
            "Run `python -m src.aiops.monitor --train-baseline` first."
        )
    return joblib.load(path)


def score_sample(artifact: dict[str, Any], sample: dict[str, Any]) -> tuple[float, bool]:
    """Return (anomaly_score, is_anomaly). Higher score = more anomalous; > 0 means anomaly."""
    model = artifact["model"]
    x = extract_features(sample)[artifact.get("feature_columns", FEATURE_COLUMNS)]
    score = float(-model.decision_function(x)[0])
    is_anomaly = bool(model.predict(x)[0] == -1)
    return round(score, 6), is_anomaly


# --------------------------------------------------------------------------- #
# Rule-based diagnostics
# --------------------------------------------------------------------------- #
def _fmt(col: str, value: float) -> str:
    unit = FEATURE_UNITS[col]
    return f"{value:.1f}{unit}" if unit else f"{value:.0f}"


def find_offenders(artifact: dict[str, Any], sample: dict[str, Any]) -> list[dict[str, Any]]:
    """Metrics that crossed a hard threshold or deviate >= Z_THRESHOLD sigma above/below baseline."""
    means, stds = artifact["baseline_mean"], artifact["baseline_std"]
    offenders = []
    for col in FEATURE_COLUMNS:
        value = float(sample[col])
        std = max(float(stds.get(col, 0.0)), BASELINE_NOISE_STD[col] * 0.5)
        z = (value - float(means[col])) / std
        over_rule = col in RULE_THRESHOLDS and value >= RULE_THRESHOLDS[col]
        # Cache-hit ratio is only bad when it drops; every other metric when it spikes.
        deviates = z <= -Z_THRESHOLD if col == "db_cache_hit_ratio" else z >= Z_THRESHOLD
        if over_rule or deviates:
            offenders.append(
                {"column": col, "value": value, "baseline": float(means[col]), "z": z,
                 "over_rule": over_rule}
            )
    return sorted(offenders, key=lambda o: abs(o["z"]), reverse=True)


def build_diagnostic_summary(
    artifact: dict[str, Any], sample: dict[str, Any], is_anomaly: bool, score: float
) -> str:
    """Concise rule-based diagnosis: which metric spiked, or a healthy confirmation."""
    offenders = find_offenders(artifact, sample)
    if not is_anomaly and not offenders:
        return (
            f"Healthy: CPU {sample['cpu_percent']:.1f}%, RAM {sample['ram_percent']:.1f}%, "
            f"Disk {sample['disk_percent']:.1f}%, DB connections "
            f"{sample['db_active_connections']:.0f}; all within baseline (score {score:.3f})."
        )
    parts = [
        f"{FEATURE_LABELS[o['column']]} {_fmt(o['column'], o['value'])} "
        f"(baseline {_fmt(o['column'], o['baseline'])}, {o['z']:+.1f} sigma)"
        for o in offenders
    ]
    if is_anomaly:
        detail = "; ".join(parts) if parts else "multivariate deviation, no single metric dominant"
        return f"Anomaly (score {score:.3f}): {detail}."
    return f"Warning (model normal, score {score:.3f}): {'; '.join(parts)}."


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def insert_telemetry(
    engine: Engine, sample: dict[str, Any], score: float, is_anomaly: bool, summary: str
) -> int:
    """Persist one scored record (always before alerting) and return its id."""
    params = {
        "cpu_percent": round(float(sample["cpu_percent"]), 2),
        "ram_percent": round(float(sample["ram_percent"]), 2),
        "disk_percent": round(float(sample["disk_percent"]), 2),
        "db_active_connections": int(round(sample["db_active_connections"])),
        "db_long_queries": int(round(sample["db_long_queries"])),
        "db_locks": int(round(sample["db_locks"])),
        "db_cache_hit_ratio": round(float(sample["db_cache_hit_ratio"]), 3),
        "db_size_mb": float(sample.get("db_size_mb", 0.0)),
        "anomaly_score": score,
        "is_anomaly": bool(is_anomaly),
        "diagnostic_summary": summary,
    }
    with engine.begin() as conn:
        return conn.execute(
            text(
                """
                INSERT INTO aiops_telemetry
                    (cpu_percent, ram_percent, disk_percent, db_active_connections,
                     db_long_queries, db_locks, db_cache_hit_ratio, db_size_mb,
                     anomaly_score, is_anomaly, diagnostic_summary, alert_sent)
                VALUES
                    (:cpu_percent, :ram_percent, :disk_percent, :db_active_connections,
                     :db_long_queries, :db_locks, :db_cache_hit_ratio, :db_size_mb,
                     :anomaly_score, :is_anomaly, :diagnostic_summary, FALSE)
                RETURNING id
                """
            ),
            params,
        ).scalar_one()


def mark_alert_sent(engine: Engine, row_id: int) -> None:
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE aiops_telemetry SET alert_sent = TRUE WHERE id = :id"), {"id": row_id}
        )


# --------------------------------------------------------------------------- #
# Telegram alerting
# --------------------------------------------------------------------------- #
def _md_escape(value: str) -> str:
    """Escape characters that break legacy Telegram Markdown."""
    return re.sub(r"([_*`\[])", r"\\\1", value)


def format_alert_message(
    sample: dict[str, Any],
    score: float,
    summary: str,
    offenders: list[dict[str, Any]],
    simulated: bool = False,
) -> str:
    """Build the structured Markdown alert (score + offending CPU/RAM/DB metrics)."""
    title = "🚨 *AIOps Anomaly Alert*" + (" _(SIMULATED)_" if simulated else "")
    lines = [
        title,
        f"*Time:* `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"*Anomaly score:* `{score:.3f}` (Isolation Forest, > 0 = anomalous)",
        "",
        "*Metrics*",
        f"• CPU: `{sample['cpu_percent']:.1f}%`",
        f"• RAM: `{sample['ram_percent']:.1f}%`",
        f"• Disk: `{sample['disk_percent']:.1f}%`",
        f"• DB connections: `{sample['db_active_connections']:.0f}`",
        f"• DB long queries: `{sample['db_long_queries']:.0f}`",
        f"• DB waiting locks: `{sample['db_locks']:.0f}`",
    ]
    if offenders:
        lines += ["", "*Offending metrics*"]
        lines += [
            f"• {FEATURE_LABELS[o['column']]}: `{_fmt(o['column'], o['value'])}` "
            f"({o['z']:+.1f} sigma)"
            for o in offenders
        ]
    lines += ["", f"*Diagnosis:* {_md_escape(summary)}"]
    lines.append("_Diagnosis and alerting only; follow the Runbook for recovery._")
    return "\n".join(lines)


def send_telegram_alert(message: str, token: str | None, chat_id: str | None) -> bool:
    """POST the alert to the Telegram Bot API. Returns True only on HTTP 200 + ok=true."""
    if not token or not chat_id:
        logger.warning("Telegram not configured; alert not sent.")
        return False
    payload = {"chat_id": chat_id, "text": message, "parse_mode": "Markdown"}
    try:
        resp = requests.post(
            TELEGRAM_API.format(token=token), json=payload, timeout=TELEGRAM_TIMEOUT_S
        )
    except requests.RequestException as exc:
        # Do not log the exception text: it embeds the request URL (and thus the bot token).
        logger.error("Telegram request failed (%s).", type(exc).__name__)
        return False
    if resp.status_code != 200:
        try:
            desc = resp.json().get("description", "")
        except ValueError:
            desc = ""
        logger.error("Telegram API returned HTTP %s: %s", resp.status_code, desc)
        return False
    logger.info("Telegram alert delivered (HTTP 200).")
    return True


# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
def score_and_persist(
    engine: Engine, artifact: dict[str, Any], sample: dict[str, Any], prefix: str = ""
) -> tuple[int, float, bool, str]:
    score, is_anomaly = score_sample(artifact, sample)
    summary = prefix + build_diagnostic_summary(artifact, sample, is_anomaly, score)
    row_id = insert_telemetry(engine, sample, score, is_anomaly, summary)
    return row_id, score, is_anomaly, summary


def run_train_baseline(engine: Engine) -> int:
    logger.info("Sampling live host/DB metrics to anchor the healthy baseline ...")
    live = [collect_metrics(engine, cpu_interval=1.0) for _ in range(N_BASELINE_DB_ROWS)]
    anchor = {c: float(np.mean([s[c] for s in live])) for c in FEATURE_COLUMNS}
    logger.info("Idle anchor: %s", {k: round(v, 2) for k, v in anchor.items()})

    baseline = generate_baseline_samples(anchor)
    artifact = train_isolation_forest(baseline)
    path = save_artifact(artifact)
    logger.info("Isolation Forest trained on %d samples -> %s", len(baseline), path)

    for sample in live:
        row_id, score, is_anom, _ = score_and_persist(
            engine, artifact, sample, prefix="[BASELINE] "
        )
        logger.info("Baseline row id=%d score=%.3f is_anomaly=%s", row_id, score, is_anom)
    return 0


def run_check(engine: Engine, simulate: bool = False) -> int:
    sample = collect_metrics(engine, cpu_interval=1.0)
    try:
        artifact = load_artifact()
    except (FileNotFoundError, TypeError, ValueError, AttributeError) as exc:
        logger.warning(
            "Isolation Forest artifact unavailable or cross-version pickle mismatch (%s: %s); "
            "fitting deterministic in-memory Isolation Forest baseline.",
            type(exc).__name__,
            exc,
        )
        healthy_anchor = {
            "cpu_percent": min(sample["cpu_percent"], 25.0),
            "ram_percent": min(sample["ram_percent"], 65.0),
            "disk_percent": min(sample["disk_percent"], 75.0),
            "db_active_connections": min(sample["db_active_connections"], 10.0),
            "db_long_queries": 0.0,
            "db_locks": 0.0,
            "db_cache_hit_ratio": max(sample["db_cache_hit_ratio"], 98.5),
        }
        artifact = train_isolation_forest(generate_baseline_samples(healthy_anchor))

    prefix = ""
    if simulate:
        logger.info("Injecting synthetic anomaly (CPU/RAM spike + DB connection surge).")
        sample = {
            **sample,
            "cpu_percent": max(sample["cpu_percent"], 96.0),
            "ram_percent": max(sample["ram_percent"], 94.0),
            "db_active_connections": sample["db_active_connections"] + 85,
            "db_long_queries": sample["db_long_queries"] + 5,
            "db_locks": sample["db_locks"] + 3,
        }
        prefix = "[SIMULATED] "

    row_id, score, is_anomaly, summary = score_and_persist(engine, artifact, sample, prefix)
    logger.info("Row id=%d score=%.3f is_anomaly=%s | %s", row_id, score, is_anomaly, summary)

    if simulate and not is_anomaly:
        logger.error("Simulated spike was NOT flagged as an anomaly (score=%.3f).", score)
        return 2

    if is_anomaly:
        token, chat_id = load_telegram_config()
        message = format_alert_message(
            sample, score, summary, find_offenders(artifact, sample), simulated=simulate
        )
        if send_telegram_alert(message, token, chat_id):
            mark_alert_sent(engine, row_id)
            logger.info("alert_sent=True for row id=%d", row_id)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline AIOps telemetry monitor")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--train-baseline", action="store_true",
                       help="Train the Isolation Forest on a healthy baseline and seed rows")
    group.add_argument("--simulate-anomaly", "--simulate", dest="simulate_anomaly", action="store_true",
                       help="Inject a synthetic spike, score, persist and send a Telegram alert")
    args = parser.parse_args(argv)

    run_id_env = (os.getenv("PIPELINE_RUN_ID") or "").strip()
    precreated_run_id = int(run_id_env) if run_id_env.isdigit() else None

    engine = get_engine()
    try:
        ensure_schema(engine)
        if args.train_baseline:
            rc = run_train_baseline(engine)
        else:
            rc = run_check(engine, simulate=args.simulate_anomaly)

        if precreated_run_id is not None:
            mode_label = "anomaly simulation" if args.simulate_anomaly else "health check"
            status_val = "success" if rc == 0 else "failed"
            summary_msg = (
                f"AIOps {mode_label} completed cleanly (exit_code={rc})."
                if rc == 0
                else f"AIOps {mode_label} exited with code {rc}."
            )
            with engine.begin() as conn:
                conn.execute(
                    text(
                        """
                        UPDATE pipeline_runs
                        SET status = :status,
                            finished_at = (NOW() AT TIME ZONE 'UTC'),
                            records_affected = :records,
                            summary_message = :summary
                        WHERE id = :run_id
                        """
                    ),
                    {
                        "status": status_val,
                        "records": 1 if rc == 0 else 0,
                        "summary": summary_msg,
                        "run_id": precreated_run_id,
                    },
                )
        return rc
    except Exception as exc:  # noqa: BLE001
        logger.error("AIOps monitor failed: %s: %s", type(exc).__name__, exc)
        if precreated_run_id is not None:
            try:
                with engine.begin() as conn:
                    conn.execute(
                        text(
                            """
                            UPDATE pipeline_runs
                            SET status = 'failed',
                                finished_at = (NOW() AT TIME ZONE 'UTC'),
                                summary_message = :summary
                            WHERE id = :run_id
                            """
                        ),
                        {
                            "summary": f"AIOps monitor failed: {type(exc).__name__}: {exc}"[:1000],
                            "run_id": precreated_run_id,
                        },
                    )
            except Exception:  # noqa: BLE001
                pass
        return 1
    finally:
        engine.dispose()


if __name__ == "__main__":
    sys.exit(main())
