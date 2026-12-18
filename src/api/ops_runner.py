"""Asynchronous worker subprocess dispatcher for Admin-triggered MLOps & AIOps jobs.

Preserves least-privilege separation:
- FastAPI web sessions (`get_db`) connect strictly as `fastapi_web` (read-only on
  analytical/model/telemetry/ops tables).
- When an authenticated Admin triggers an operational job via `/api/admin/ops/trigger`,
  this dispatcher passes `pipeline_rw` worker credentials to the isolated Python CLI
  subprocess and records/updates the execution audit row in `pipeline_runs`.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.api.config import PROJECT_ROOT, get_settings
from src.db import _resolve_host_port_db

logger = logging.getLogger("api.ops_runner")

JOB_SPECS: dict[str, dict[str, Any]] = {
    "etl_daily": {
        "module_args": ["-m", "src.etl.pipeline", "--mode", "daily"],
        "display": "python -m src.etl.pipeline --mode daily",
        "initial_summary": "Admin triggered daily OHLCV ETL + 100-day indicator refresh.",
    },
    "batch_inference": {
        "module_args": ["-m", "src.inference.predict"],
        "display": "python -m src.inference.predict",
        "initial_summary": "Admin triggered multi-horizon (T+1..T+5) ONNX/Joblib batch inference.",
    },
    "aiops_check": {
        "module_args": ["-m", "src.aiops.monitor"],
        "display": "python -m src.aiops.monitor",
        "initial_summary": "Admin triggered live AIOps Isolation Forest health check.",
    },
    "aiops_simulate": {
        "module_args": ["-m", "src.aiops.monitor", "--simulate"],
        "display": "python -m src.aiops.monitor --simulate",
        "initial_summary": "Admin triggered synthetic AIOps anomaly simulation.",
    },
}

_LOCK = threading.Lock()
_ACTIVE_PROCESSES: dict[str, subprocess.Popen[str]] = {}


def _build_pipeline_worker_engine() -> Engine:
    """Create a short-lived SQLAlchemy Engine authenticated strictly as `pipeline_rw`."""
    from urllib.parse import quote_plus

    cfg = get_settings()
    host, port, db_name, _ = _resolve_host_port_db()
    user = cfg.pipeline_db_user
    pw = cfg.pipeline_db_password
    safe_user = quote_plus(user) if any(ch in user for ch in "@:/?#%") else user
    safe_pw = quote_plus(pw) if any(ch in pw for ch in "@:/?#%") else pw
    url = f"postgresql+psycopg2://{safe_user}:{safe_pw}@{host}:{port}/{db_name}"
    return create_engine(url, pool_pre_ping=True)


def _reap_finished_locked() -> None:
    finished = [jt for jt, proc in _ACTIVE_PROCESSES.items() if proc.poll() is not None]
    for jt in finished:
        _ACTIVE_PROCESSES.pop(jt, None)


def get_active_job_types() -> list[str]:
    """Return job_type slugs currently running in active background subprocesses."""
    with _LOCK:
        _reap_finished_locked()
        return sorted(_ACTIVE_PROCESSES.keys())


def _build_worker_subprocess_env(run_id: int, admin_user_id: int) -> dict[str, str]:
    """Construct subprocess environment variables scoped to the `pipeline_rw` worker role."""
    cfg = get_settings()
    env = os.environ.copy()
    env["POSTGRES_USER"] = cfg.pipeline_db_user
    env["POSTGRES_PASSWORD"] = cfg.pipeline_db_password
    env["DB_USER"] = cfg.pipeline_db_user
    env["DB_PASSWORD"] = cfg.pipeline_db_password
    env["PIPELINE_DB_USER"] = cfg.pipeline_db_user
    env["PIPELINE_DB_PASSWORD"] = cfg.pipeline_db_password
    env["PIPELINE_RUN_ID"] = str(run_id)
    env["PIPELINE_TRIGGER_SOURCE"] = "admin_manual"
    env["PIPELINE_TRIGGERED_BY_USER_ID"] = str(admin_user_id)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _supervise_subprocess(
    job_type: str,
    run_id: int,
    proc: subprocess.Popen[str],
) -> None:
    """Drain subprocess output asynchronously and guarantee `pipeline_runs` finalization."""
    output_tail = ""
    return_code = 1
    try:
        stdout_data, _ = proc.communicate()
        return_code = proc.returncode if proc.returncode is not None else 1
        if stdout_data:
            lines = [ln.strip() for ln in stdout_data.strip().splitlines() if ln.strip()]
            output_tail = " | ".join(lines[-3:])[:800]
    except Exception as exc:  # noqa: BLE001
        logger.error("Error supervising %s (run_id=%d): %s", job_type, run_id, exc)
        output_tail = f"Supervisor error: {type(exc).__name__}: {exc}"[:800]
        return_code = 1
    finally:
        with _LOCK:
            if _ACTIVE_PROCESSES.get(job_type) is proc:
                _ACTIVE_PROCESSES.pop(job_type, None)

    # Fallback finalization in case the worker CLI exited before updating `pipeline_runs`
    worker_engine = _build_pipeline_worker_engine()
    try:
        finished_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        final_status = "success" if return_code == 0 else "failed"
        fallback_msg = (
            output_tail
            if output_tail
            else f"Job '{job_type}' finished with exit code {return_code}."
        )
        with worker_engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE pipeline_runs
                    SET status = :status,
                        finished_at = :finished_at,
                        summary_message = :summary
                    WHERE id = :run_id
                      AND status = 'running'
                    """
                ),
                {
                    "status": final_status,
                    "finished_at": finished_utc,
                    "summary": fallback_msg,
                    "run_id": run_id,
                },
            )
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed fallback finalize for run_id=%d: %s", run_id, exc)
    finally:
        worker_engine.dispose()


def trigger_background_job(job_type: str, admin_user_id: int) -> dict[str, Any]:
    """Validate concurrency, record `pipeline_runs` row, and spawn background CLI subprocess."""
    if job_type not in JOB_SPECS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Loại tác vụ '{job_type}' không được hỗ trợ.",
        )

    spec = JOB_SPECS[job_type]

    with _LOCK:
        _reap_finished_locked()
        if job_type in _ACTIVE_PROCESSES:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Tiến trình '{job_type}' đang chạy ngầm. "
                    "Vui lòng đợi tiến trình hiện tại hoàn tất trước khi kích hoạt lại."
                ),
            )

        worker_engine = _build_pipeline_worker_engine()
        try:
            with worker_engine.begin() as conn:
                already_running_db = conn.execute(
                    text(
                        """
                        SELECT id
                        FROM pipeline_runs
                        WHERE job_type = :job_type
                          AND status = 'running'
                          AND started_at > ((NOW() AT TIME ZONE 'UTC') - INTERVAL '30 minutes')
                        LIMIT 1
                        """
                    ),
                    {"job_type": job_type},
                ).scalar_one_or_none()

                if already_running_db is not None:
                    raise HTTPException(
                        status_code=status.HTTP_409_CONFLICT,
                        detail=(
                            f"Tiến trình '{job_type}' (run_id={already_running_db}) đang ở trạng thái chạy. "
                            "Vui lòng đợi hoàn tất."
                        ),
                    )

                started_utc = datetime.now(timezone.utc).replace(tzinfo=None)
                run_id = int(
                    conn.execute(
                        text(
                            """
                            INSERT INTO pipeline_runs (
                                job_type, trigger_source, triggered_by_user_id,
                                status, started_at, records_affected, summary_message
                            )
                            VALUES (
                                :job_type, 'admin_manual', :admin_uid,
                                'running', :started_at, 0, :summary_message
                            )
                            RETURNING id
                            """
                        ),
                        {
                            "job_type": job_type,
                            "admin_uid": int(admin_user_id),
                            "started_at": started_utc,
                            "summary_message": spec["initial_summary"],
                        },
                    ).scalar_one()
                )

            cmd = [sys.executable, *spec["module_args"]]
            if job_type == "batch_inference":
                cmd.extend(
                    [
                        "--trigger-source",
                        "admin_manual",
                        "--triggered-by-user-id",
                        str(admin_user_id),
                    ]
                )

            worker_env = _build_worker_subprocess_env(run_id=run_id, admin_user_id=admin_user_id)
            proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            _ACTIVE_PROCESSES[job_type] = proc
        finally:
            worker_engine.dispose()

    watcher = threading.Thread(
        target=_supervise_subprocess,
        args=(job_type, run_id, proc),
        name=f"ops-watcher-{job_type}-{run_id}",
        daemon=True,
    )
    watcher.start()

    return {
        "run_id": run_id,
        "job_type": job_type,
        "trigger_source": "admin_manual",
        "triggered_by_user_id": int(admin_user_id),
        "status": "running",
        "command": spec["display"],
        "started_at": started_utc,
        "message": f"Đã kích hoạt tiến trình '{job_type}' chạy nền thành công (Mã phiên #{run_id}).",
    }
