"""FastAPI application entrypoint (`src.api.main:app`) for Stock MLOps & AIOps Cloud (v4).

Constraints (Overview_v4_EN.md):
- Connects to PostgreSQL strictly using the least-privilege `fastapi_web` role.
- Zero PyTorch / TensorFlow imports; zero external generative-AI / LLM API calls.
- Enforces server-side JWT + bcrypt RBAC across Guest, User, and Admin (`/api/admin/*`) tiers.
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.config import settings
from src.api.database import get_db
from src.api.routers import admin, auth, forecasts, market, user
from src.api.schemas import HealthResponse

app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description=(
        "Production FastAPI REST backend for automated US stock OHLCV analytics, "
        "XGBoost vs. LSTM (ONNX) multi-horizon forecasting, JWT + bcrypt RBAC, "
        "and Admin-isolated AIOps/MLOps operations on Microsoft Azure."
    ),
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse, tags=["System Health"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify PostgreSQL connectivity and confirm active least-privilege DB role."""
    try:
        db_role = str(db.execute(text("SELECT current_user")).scalar_one())
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Không thể kết nối cơ sở dữ liệu PostgreSQL: {type(exc).__name__}",
        ) from exc

    return HealthResponse(
        status="ok",
        service="stock-mlops-fastapi",
        version=settings.app_version,
        database="connected",
        db_role=db_role,
        timestamp=datetime.now(timezone.utc),
    )


app.include_router(auth.router)
app.include_router(market.router)
app.include_router(forecasts.router)
app.include_router(user.router)
app.include_router(admin.router)
