"""Apache Airflow DAG: Continuous Offline AIOps Telemetry Monitor & Telegram Alerting.

Schedule
--------
``*/5 * * * *`` (every 5 minutes). Samples host CPU/RAM/Disk (``psutil``) and PostgreSQL
diagnostic views (``pg_stat_activity``, ``pg_locks``, ``pg_stat_database``), scores the
telemetry vector locally with a custom-trained ``IsolationForest`` (scikit-learn),
persists **every** record to ``aiops_telemetry`` before branching, and dispatches a
structured Telegram webhook alert when ``is_anomaly`` is True (diagnosis/alerting only,
100% inside the VPC; Overview v3, Section 3.1c & 5.5).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

DAG_ID = "aiops_health_monitor"
SCHEDULE_CRON = "*/5 * * * *"

PROJECT_DIR = os.getenv(
    "STOCK_MLOPS_PROJECT_DIR",
    str(Path(__file__).resolve().parents[2]),
)

DEFAULT_ARGS = {
    "owner": "stock-mlops",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
    "execution_timeout": timedelta(minutes=4),
}

with DAG(
    dag_id=DAG_ID,
    description=(
        "5-minute offline Isolation Forest telemetry scoring (psutil + pg_stat_*) "
        "with PostgreSQL logging and structured Telegram anomaly alerts"
    ),
    default_args=DEFAULT_ARGS,
    schedule=SCHEDULE_CRON,
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    tags=["stock-mlops", "aiops", "isolation-forest", "monitoring"],
) as dag:
    monitor_task = BashOperator(
        task_id="aiops_telemetry_check",
        bash_command="python -m src.aiops.monitor",
        cwd=PROJECT_DIR,
    )
