"""Apache Airflow DAG: Automated Daily Stock ETL, Batch Inference & S3 Artifact Sync.

Schedule
--------
``0 22 * * 1-5`` (22:00 UTC Monday-Friday, after the 16:00 ET US market close in both
EDT and EST). Sequential execution (`max_active_runs=1`) protects the 2 GB RAM EC2
budget (Overview v3, Section 3.2 & 3.4 #7).

Task Chain
----------
1. ``etl_pipeline``     -> ``python -m src.etl.pipeline``
   Extracts post-close OHLCV for the 7 locked US tech tickers via yfinance, cleans and
   upserts ``stock_ohlcv``, and refreshes ``stock_indicators`` using a 100-trading-day
   trailing lookback from PostgreSQL (no NaNs, no data leakage).
2. ``batch_inference``  -> ``python -m src.inference.predict``
   Reconciles prior pending forecasts against actual closes and runs lightweight CPU
   inference (XGBoost via ``joblib`` + LSTM via ``onnxruntime``, zero PyTorch footprint)
   over the trailing 100-day window.
3. ``s3_artifact_sync`` -> ``python -m src.cloud.s3_sync --upload``
   Publishes versioned model artifacts (``models/v1/``, ``models/aiops/``) and
   evaluation reports to AWS S3 (or logs a warning and exits 0 if S3 is unconfigured).
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator

DAG_ID = "stock_daily_pipeline"
SCHEDULE_CRON = "0 22 * * 1-5"

PROJECT_DIR = os.getenv(
    "STOCK_MLOPS_PROJECT_DIR",
    str(Path(__file__).resolve().parents[2]),
)

DEFAULT_ARGS = {
    "owner": "stock-mlops",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(minutes=30),
}

with DAG(
    dag_id=DAG_ID,
    description=(
        "Post-close US stock ETL + 100-day feature engineering -> "
        "XGBoost/LSTM(ONNX) batch inference -> AWS S3 artifact sync"
    ),
    default_args=DEFAULT_ARGS,
    schedule=SCHEDULE_CRON,
    start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
    catchup=False,
    max_active_runs=1,
    tags=["stock-mlops", "etl", "inference", "s3"],
) as dag:
    etl_task = BashOperator(
        task_id="etl_pipeline",
        bash_command="python -m src.etl.pipeline",
        cwd=PROJECT_DIR,
    )

    inference_task = BashOperator(
        task_id="batch_inference",
        bash_command="python -m src.inference.predict",
        cwd=PROJECT_DIR,
    )

    s3_sync_task = BashOperator(
        task_id="s3_artifact_sync",
        bash_command="python -m src.cloud.s3_sync --upload",
        cwd=PROJECT_DIR,
    )

    etl_task >> inference_task >> s3_sync_task
