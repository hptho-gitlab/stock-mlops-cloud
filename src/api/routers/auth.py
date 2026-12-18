"""Authentication endpoints (`/api/auth/*`): register, login, and current user profile."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.api.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from src.api.database import get_db
from src.api.schemas import (
    AuthTokenResponse,
    LoginRequest,
    RegisterRequest,
    UserProfile,
)

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_user(
    payload: RegisterRequest,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Register a new standard `role='user'` account with salted bcrypt password hashing."""
    email = payload.email.strip().lower()
    if len(payload.password) < 6:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mật khẩu phải có ít nhất 6 ký tự.",
        )

    existing = db.execute(
        text("SELECT id FROM users WHERE LOWER(email) = :email"),
        {"email": email},
    ).first()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Địa chỉ email này đã được đăng ký trong hệ thống.",
        )

    resolved_name = (payload.full_name or "").strip()
    if not resolved_name:
        resolved_name = email.split("@", 1)[0]

    pw_hash = hash_password(payload.password)
    try:
        new_user = (
            db.execute(
                text(
                    """
                    INSERT INTO users (
                        email, password_hash, full_name, role, is_locked, last_login_at
                    )
                    VALUES (
                        :email, :password_hash, :full_name, 'user', FALSE, NOW()
                    )
                    RETURNING id, email, full_name, role, is_locked, created_at, last_login_at
                    """
                ),
                {
                    "email": email,
                    "password_hash": pw_hash,
                    "full_name": resolved_name,
                },
            )
            .mappings()
            .one()
        )
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Địa chỉ email này đã được đăng ký trong hệ thống.",
        ) from exc

    token, expires_in = create_access_token(
        user_id=int(new_user["id"]),
        email=str(new_user["email"]),
        role=str(new_user["role"]),
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserProfile(**dict(new_user)),
    )


@router.post("/login", response_model=AuthTokenResponse)
def login_user(
    payload: LoginRequest,
    db: Session = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticate email + bcrypt password, reject locked accounts (403), and update `last_login_at`."""
    email = payload.email.strip().lower()
    row = (
        db.execute(
            text(
                """
                SELECT id, email, password_hash, full_name, role, is_locked, created_at, last_login_at
                FROM users
                WHERE LOWER(email) = :email
                """
            ),
            {"email": email},
        )
        .mappings()
        .first()
    )

    if row is None or not verify_password(payload.password, str(row["password_hash"])):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email hoặc mật khẩu không chính xác.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if bool(row["is_locked"]):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tài khoản của bạn đã bị khóa bởi Quản trị viên. Vui lòng liên hệ bộ phận hỗ trợ.",
        )

    updated = (
        db.execute(
            text(
                """
                UPDATE users
                SET last_login_at = NOW()
                WHERE id = :user_id
                RETURNING id, email, full_name, role, is_locked, created_at, last_login_at
                """
            ),
            {"user_id": int(row["id"])},
        )
        .mappings()
        .one()
    )
    db.commit()

    token, expires_in = create_access_token(
        user_id=int(updated["id"]),
        email=str(updated["email"]),
        role=str(updated["role"]),
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserProfile(**dict(updated)),
    )


@router.get("/me", response_model=UserProfile)
def get_me(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> UserProfile:
    """Return the authenticated user's live database profile."""
    return UserProfile(**current_user)
