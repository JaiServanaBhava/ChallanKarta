"""JWT authentication, bcrypt password hashing, and role/district authorization."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import OAuth2PasswordBearer
from jwt.exceptions import InvalidTokenError
from pydantic import BaseModel

from .database import db_session

SECRET_KEY = os.getenv(
    "CHALLANKARTA_SECRET_KEY",
    "ap-traffic-challankarta-dev-secret-9e4d2c7b1a8f5e3d0c6b4a2f1e8d7c6b",
)
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "480"))

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login")


class AuthUser(BaseModel):
    id: int
    user_uid: str = ""
    username: str
    name: str
    badge_id: str
    district: str
    email: str
    phone: str
    role: str
    hide_name_in_challan: bool = False
    device_fp: str = "web-officer"


class AuthCitizen(BaseModel):
    id: int
    user_uid: str = ""
    username: str
    name: str
    phone: str
    district: str
    lat: float | None = None
    lng: float | None = None
    last_address: str = ""
    role: str = "CITIZEN"


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))
    except Exception:
        return False


def create_access_token(data: dict[str, Any], expires_delta: timedelta | None = None) -> str:
    to_encode = data.copy()
    expire = datetime.now(UTC) + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    to_encode["exp"] = expire
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


def get_user_by_username(username: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM users WHERE LOWER(username) = LOWER(?)", (username,)).fetchone()
        return dict(row) if row else None


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    user = get_user_by_username(username)
    if not user or not verify_password(password, user["password_hash"]):
        return None
    return user


def get_citizen_by_username(username: str) -> dict[str, Any] | None:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM citizens WHERE LOWER(username) = LOWER(?)", (username,)).fetchone()
        return dict(row) if row else None


def get_citizen_by_identifier(identifier: str) -> dict[str, Any] | None:
    """Look up citizen account by username OR mobile number (supports optional +91 prefix)."""
    raw = (identifier or "").strip()
    if not raw:
        return None
    digits = "".join(ch for ch in raw if ch.isdigit())
    phone_cand = digits[-10:] if len(digits) >= 10 else digits
    with db_session() as conn:
        row = conn.execute(
            "SELECT * FROM citizens WHERE LOWER(username) = LOWER(?) OR (phone != '' AND (phone = ? OR phone = ?))",
            (raw, raw, phone_cand),
        ).fetchone()
        return dict(row) if row else None


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)]) -> AuthUser:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        role = payload.get("role")
        if not username or role not in ("OFFICER", "SUPERVISOR"):
            raise credentials_exception
        device_fp = str(payload.get("device_fp") or "unknown-device")
    except InvalidTokenError:
        raise credentials_exception

    user = get_user_by_username(username)
    if not user:
        raise credentials_exception

    return AuthUser(
        id=user["id"],
        user_uid=user.get("user_uid", ""),
        username=user["username"],
        name=user["name"],
        badge_id=user["badge_id"],
        district=user["district"],
        email=user["email"],
        phone=user["phone"],
        role=user["role"],
        hide_name_in_challan=bool(user.get("hide_name_in_challan", 0)),
        device_fp=device_fp,
    )


async def get_current_citizen(token: Annotated[str, Depends(oauth2_scheme)]) -> AuthCitizen:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired citizen session",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if not username or payload.get("role") != "CITIZEN":
            raise credentials_exception
    except InvalidTokenError:
        raise credentials_exception

    cit = get_citizen_by_username(username)
    if not cit:
        raise credentials_exception

    return AuthCitizen(
        id=cit["id"],
        user_uid=cit.get("user_uid", ""),
        username=cit["username"],
        name=cit["name"],
        phone=cit["phone"],
        district=cit["district"],
        lat=cit["lat"],
        lng=cit["lng"],
        last_address=cit["last_address"],
    )


def get_optional_citizen(request: Request) -> AuthCitizen | None:
    """Decode Bearer citizen JWT if present on public/submission endpoints."""
    auth_hdr = request.headers.get("Authorization", "")
    if not auth_hdr.startswith("Bearer "):
        return None
    token = auth_hdr[7:].strip()
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        if payload.get("role") != "CITIZEN":
            return None
        cit = get_citizen_by_username(str(payload.get("sub") or ""))
        if not cit:
            return None
        return AuthCitizen(
            id=cit["id"],
            user_uid=cit.get("user_uid", ""),
            username=cit["username"],
            name=cit["name"],
            phone=cit["phone"],
            district=cit["district"],
            lat=cit["lat"],
            lng=cit["lng"],
            last_address=cit["last_address"],
        )
    except Exception:
        return None


def require_uploader(request: Request) -> dict[str, str]:
    """Authenticate Citizen/Official uploader if signed in, or fall back cleanly to device guest session (no 401 block)."""
    auth_hdr = request.headers.get("Authorization", "")
    if auth_hdr.startswith("Bearer "):
        token = auth_hdr[7:].strip()
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
            sub = str(payload.get("sub") or "")
            role = str(payload.get("role") or "")
            if role == "CITIZEN":
                cit = get_citizen_by_username(sub)
                if cit:
                    return {
                        "role": "CITIZEN",
                        "user_uid": cit.get("user_uid", ""),
                        "username": cit["username"],
                        "citizen_username": cit["username"],
                        "name": cit["name"],
                    }
            if role in ("OFFICER", "SUPERVISOR"):
                user = get_user_by_username(sub)
                if user:
                    return {
                        "role": role,
                        "user_uid": user.get("user_uid", ""),
                        "username": user["username"],
                        "citizen_username": "",
                        "name": user["name"],
                    }
        except InvalidTokenError:
            pass

    dev_fp = (request.headers.get("X-Device-FP") or "guest-browser").strip()[:48]
    return {
        "role": "CITIZEN",
        "user_uid": f"CK-GUEST-{dev_fp[:8].upper()}",
        "username": "",
        "citizen_username": "",
        "name": "Citizen Reporter",
    }


def ensure_district_access(user: AuthUser, target_district: str, allow_all_locations: bool = False) -> None:
    """Enforce district-level scoping for officers; supervisors may override with toggle."""
    if user.role == "SUPERVISOR" and allow_all_locations:
        return
    if user.district.lower() != target_district.lower():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"District scope restriction: you are assigned to {user.district} "
                f"and cannot adjudicate reports in {target_district}."
            ),
        )
