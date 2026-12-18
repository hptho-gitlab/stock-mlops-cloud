"""Strictly Admin-only endpoints (`/api/admin/*`): AIOps telemetry, User locking, MLOps console."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Query, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.auth import require_admin
from src.api.database import get_db
from src.api.ops_runner import get_active_job_types, trigger_background_job
from src.api.schemas import (
    AdminAiopsResponse,
    AdminOpsRunsResponse,
    AdminUsersListResponse,
    AiopsSummaryStats,
    AiopsTelemetryPoint,
    LockUserRequest,
    LockUserResponse,
    OpsTriggerRequest,
    OpsTriggerResponse,
    PipelineRunItem,
    UserProfile,
)

router = APIRouter(prefix="/api/admin", tags=["Admin Console (AIOps, Users & MLOps)"])


def _row_to_telemetry_point(row: Any) -> AiopsTelemetryPoint:
    return AiopsTelemetryPoint(
        id=int(row["id"]),
        recorded_at=row["recorded_at"],
        cpu_percent=round(float(row["cpu_percent"]), 2),
        ram_percent=round(float(row["ram_percent"]), 2),
        disk_percent=round(float(row["disk_percent"]), 2),
        db_active_connections=int(row["db_active_connections"]),
        db_long_queries=int(row["db_long_queries"]),
        db_locks=int(row["db_locks"]),
        db_cache_hit_ratio=(
            round(float(row["db_cache_hit_ratio"]), 3)
            if row["db_cache_hit_ratio"] is not None
            else None
        ),
        db_size_mb=(
            round(float(row["db_size_mb"]), 2) if row["db_size_mb"] is not None else None
        ),
        anomaly_score=round(float(row["anomaly_score"]), 6),
        is_anomaly=bool(row["is_anomaly"]),
        diagnostic_summary=row["diagnostic_summary"],
        alert_sent=bool(row["alert_sent"]),
    )


# --------------------------------------------------------------------------- #
# 1. Infrastructure & AIOps Isolation Forest Telemetry
# --------------------------------------------------------------------------- #
@router.get("/aiops", response_model=AdminAiopsResponse)
def get_admin_aiops_telemetry(
    limit: int = Query(default=100, ge=1, le=500),
    _admin: dict[str, Any] = Depends(require_admin),
    db: Session = Depends(get_db),
) -> AdminAiopsResponse:
    """Return latest host/DB telemetry snapshot, anomaly stats summary, and full time series."""
    rows_desc = (
        db.execute(
            text(
                """
                SELECT
                    id, recorded_at, cpu_percent, ram_percent, disk_percent,
                    db_active_connections, db_long_queries, db_locks,
                    db_cache_hit_ratio, db_size_mb,
                    anomaly_score, is_anomaly, diagnostic_summary, alert_sent
                FROM aiops_telemetry
                ORDER BY recorded_at DESC, id DESC
                LIMIT :limit
                """
            ),
            {"limit": limit},
        )
        .mappings()
        .all()
    )

    agg = (
        db.execute(
            text(
                """
                SELECT
                    COUNT(*) AS total_samples,
                    COUNT(*) FILTER (WHERE is_anomaly = TRUE) AS anomaly_count,
                    COUNT(*) FILTER (WHERE alert_sent = TRUE) AS alerts_sent_count,
                    COUNT(*) FILTER (
                        WHERE is_anomaly = TRUE
                          AND recorded_at >= (NOW() - INTERVAL '24 hours')
                    ) AS anomalies_last_24h,
                    COALESCE(AVG(cpu_percent), 0) AS avg_cpu,
                    COALESCE(AVG(ram_percent), 0) AS avg_ram,
                    COALESCE(AVG(disk_percent), 0) AS avg_disk,
                    COALESCE(MAX(anomaly_score), 0) AS max_score
                FROM aiops_telemetry
                """
            )
        )
        .mappings()
        .one()
    )

    points_desc = [_row_to_telemetry_point(r) for r in rows_desc]
    latest_point = points_desc[0] if points_desc else None
    points_asc = list(reversed(points_desc))

    total_samples = int(agg["total_samples"] or 0)
    anomaly_count = int(agg["anomaly_count"] or 0)
    anomaly_rate = (
        round((anomaly_count / total_samples) * 100.0, 2) if total_samples > 0 else 0.0
    )

    if latest_point is None:
        sys_status = "Chưa có dữ liệu giám sát"
    elif latest_point.is_anomaly:
        sys_status = "Cảnh báo bất thường"
    else:
        sys_status = "Hoạt động ổn định"

    summary = AiopsSummaryStats(
        system_status=sys_status,
        total_samples=total_samples,
        anomaly_count=anomaly_count,
        anomaly_rate_pct=anomaly_rate,
        alerts_sent_count=int(agg["alerts_sent_count"] or 0),
        anomalies_last_24h=int(agg["anomalies_last_24h"] or 0),
        avg_cpu_percent=round(float(agg["avg_cpu"] or 0.0), 2),
        avg_ram_percent=round(float(agg["avg_ram"] or 0.0), 2),
        avg_disk_percent=round(float(agg["avg_disk"] or 0.0), 2),
        max_anomaly_score=round(float(agg["max_score"] or 0.0), 6),
    )

    return AdminAiopsResponse(
        latest=latest_point,
        summary=summary,
        time_series=points_asc,
    )


# --------------------------------------------------------------------------- #
# 2. User Account Management & Lock/Unlock
# --------------------------------------------------------------------------- #
@router.get("/users", response_model=AdminUsersListResponse)
def list_all_users(
    _admin: dict[str, Any] = Depends(require_admin),
    db: Session = Depends(get_db),
) -> AdminUsersListResponse:
    """List all registered accounts (User & Admin) excluding password hashes."""
    rows = (
        db.execute(
            text(
                """
                SELECT id, email, full_name, role, is_locked, created_at, last_login_at
                FROM users
                ORDER BY id ASC
                """
            )
        )
        .mappings()
        .all()
    )
    users = [UserProfile(**dict(r)) for r in rows]
    return AdminUsersListResponse(count=len(users), users=users)


@router.patch("/users/{user_id}/lock", response_model=LockUserResponse)
def toggle_user_lock(
    user_id: int,
    payload: LockUserRequest | None = Body(default=None),
    current_admin: dict[str, Any] = Depends(require_admin),
    db: Session = Depends(get_db),
) -> LockUserResponse:
    """Toggle `is_locked` (or set explicit boolean), preventing an Admin from locking themselves."""
    if int(user_id) == int(current_admin["id"]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Quản trị viên không thể tự khóa hoặc thay đổi trạng thái khóa tài khoản của chính mình.",
        )

    target = (
        db.execute(
            text(
                """
                SELECT id, email, full_name, role, is_locked, created_at, last_login_at
                FROM users
                WHERE id = :user_id
                """
            ),
            {"user_id": user_id},
        )
        .mappings()
        .first()
    )
    if target is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Không tìm thấy tài khoản người dùng (id={user_id}).",
        )

    new_locked = (
        bool(payload.is_locked)
        if (payload is not None and payload.is_locked is not None)
        else (not bool(target["is_locked"]))
    )

    updated = (
        db.execute(
            text(
                """
                UPDATE users
                SET is_locked = :is_locked
                WHERE id = :user_id
                RETURNING id, email, full_name, role, is_locked, created_at, last_login_at
                """
            ),
            {"is_locked": new_locked, "user_id": user_id},
        )
        .mappings()
        .one()
    )
    db.commit()

    action_text = "Đã khóa" if new_locked else "Đã mở khóa"
    return LockUserResponse(
        message=f"{action_text} tài khoản {updated['email']} thành công.",
        user=UserProfile(**dict(updated)),
    )


# --------------------------------------------------------------------------- #
# 3. MLOps Operations Audit Log & Asynchronous Manual Job Triggers
# --------------------------------------------------------------------------- #
@router.get("/ops/runs", response_model=AdminOpsRunsResponse)
def list_pipeline_runs(
    limit: int = Query(default=50, ge=1, le=200),
    _admin: dict[str, Any] = Depends(require_admin),
    db: Session = Depends(get_db),
) -> AdminOpsRunsResponse:
    """Return recent scheduled and Admin-triggered MLOps execution logs from `pipeline_runs`."""
    rows = (
        db.execute(
            text(
                """
                SELECT
                    pr.id,
                    pr.job_type,
                    pr.trigger_source,
                    pr.triggered_by_user_id,
                    u.email AS triggered_by_email,
                    pr.status,
                    pr.started_at,
                    pr.finished_at,
                    pr.records_affected,
                    pr.summary_message
                FROM pipeline_runs pr
                LEFT JOIN users u ON u.id = pr.triggered_by_user_id
                ORDER BY pr.started_at DESC, pr.id DESC
                LIMIT :limit
                """
            ),
            {"limit": limit},
        )
        .mappings()
        .all()
    )

    runs: list[PipelineRunItem] = []
    for r in rows:
        duration_s: float | None = None
        if r["started_at"] is not None and r["finished_at"] is not None:
            delta = (r["finished_at"] - r["started_at"]).total_seconds()
            duration_s = round(max(float(delta), 0.0), 2)

        runs.append(
            PipelineRunItem(
                id=int(r["id"]),
                job_type=str(r["job_type"]),
                trigger_source=str(r["trigger_source"]),
                triggered_by_user_id=(
                    int(r["triggered_by_user_id"])
                    if r["triggered_by_user_id"] is not None
                    else None
                ),
                triggered_by_email=r["triggered_by_email"],
                status=r["status"],
                started_at=r["started_at"],
                finished_at=r["finished_at"],
                duration_seconds=duration_s,
                records_affected=int(r["records_affected"] or 0),
                summary_message=r["summary_message"],
            )
        )

    return AdminOpsRunsResponse(
        count=len(runs),
        active_jobs=get_active_job_types(),
        runs=runs,
    )


@router.post(
    "/ops/trigger",
    response_model=OpsTriggerResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def trigger_mlops_job(
    payload: OpsTriggerRequest,
    current_admin: dict[str, Any] = Depends(require_admin),
) -> OpsTriggerResponse:
    """Launch an asynchronous background worker CLI subprocess using `pipeline_rw` DB credentials."""
    launch_info = trigger_background_job(
        job_type=payload.job_type,
        admin_user_id=int(current_admin["id"]),
    )
    return OpsTriggerResponse(**launch_info)
