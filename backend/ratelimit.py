"""Server-authoritative rate limiting, citizen reward tiers, certificates, and reputation tracking."""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException, Request, status

from .database import db_session

IST = timezone(timedelta(hours=5, minutes=30))
BASE_DAILY_LIMIT = 10

_DEFAULT_UNLIMITED_TESTERS = {"anitha_vja"}


def _get_unlimited_users() -> set[str]:
    raw = os.getenv("CHALLANKARTA_UNLIMITED_USERS", "").strip()
    extra = {u.strip().lower() for u in raw.split(",") if u.strip()}
    return {u.lower() for u in _DEFAULT_UNLIMITED_TESTERS} | extra


def _today_ist() -> str:
    return datetime.now(IST).strftime("%Y-%m-%d")


def _now_iso() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def compute_citizen_tier(accepted: int) -> dict[str, Any]:
    """Map accepted report count to Certificate Tier and daily attempt allowance."""
    if accepted >= 5000:
        return {
            "tier": "Platinum",
            "badge": "👑 Platinum Certificate",
            "daily_limit": -1,
            "unlimited": True,
            "next_tier": None,
            "next_threshold": 5000,
            "progress_pct": 100,
        }
    if accepted >= 1000:
        return {
            "tier": "Diamond",
            "badge": "💎 Diamond Certificate",
            "daily_limit": 50,
            "unlimited": False,
            "next_tier": "Platinum",
            "next_threshold": 5000,
            "progress_pct": min(100, int((accepted / 5000) * 100)),
        }
    if accepted >= 500:
        return {
            "tier": "Gold",
            "badge": "🥇 Gold Certificate",
            "daily_limit": 50,
            "unlimited": False,
            "next_tier": "Diamond",
            "next_threshold": 1000,
            "progress_pct": min(100, int((accepted / 1000) * 100)),
        }
    if accepted >= 100:
        return {
            "tier": "Silver",
            "badge": "🥈 Silver Certificate",
            "daily_limit": 20,
            "unlimited": False,
            "next_tier": "Gold",
            "next_threshold": 500,
            "progress_pct": min(100, int((accepted / 500) * 100)),
        }
    if accepted >= 10:
        return {
            "tier": "Bronze",
            "badge": "🥉 Bronze Certificate",
            "daily_limit": 10,
            "unlimited": False,
            "next_tier": "Silver",
            "next_threshold": 100,
            "progress_pct": min(100, int((accepted / 100) * 100)),
        }
    return {
        "tier": "Starter",
        "badge": "Citizen Reporter",
        "daily_limit": 10,
        "unlimited": False,
        "next_tier": "Bronze",
        "next_threshold": 10,
        "progress_pct": min(100, int((accepted / 10) * 100)),
    }


def build_reporter_fp(request: Request, client_fp: str | None) -> str:
    """Combine localStorage device ID with hashed client IP for abuse resistance."""
    raw_fp = (client_fp or "anon-browser").strip()[:64]
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    xff = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    client_ip = cf_ip or xff or (request.client.host if request.client else "127.0.0.1")
    ip_hash = hashlib.sha256(client_ip.encode("utf-8")).hexdigest()[:12]
    return f"{raw_fp}:{ip_hash}"


def get_reporter_status(fp: str, citizen_username: str | None = None) -> dict[str, Any]:
    """Return server-tracked daily quota, reputation score, points, and certificate tier."""
    day = _today_ist()
    key = f"citizen:{citizen_username}" if citizen_username else fp

    with db_session() as conn:
        rl = conn.execute(
            "SELECT count FROM daily_rate_limits WHERE fp = ? AND day = ?",
            (key, day),
        ).fetchone()
        if citizen_username:
            cit = conn.execute(
                "SELECT points, accepted_reports, total_reports, rejected_reports, reputation_score FROM citizens WHERE username = ?",
                (citizen_username,),
            ).fetchone()
            accepted = int(cit["accepted_reports"]) if cit else 0
            points = int(cit["points"]) if cit else 0
            total_reports = int(cit["total_reports"]) if cit else 0
            rejected_reports = int(cit["rejected_reports"]) if cit else 0
            score = int(cit["reputation_score"]) if cit else 100
        else:
            rep = conn.execute(
                "SELECT score, total_reports, rejected_reports FROM reporters WHERE fp = ?",
                (fp,),
            ).fetchone()
            accepted = 0
            points = 0
            score = int(rep["score"]) if rep else 100
            total_reports = int(rep["total_reports"]) if rep else 0
            rejected_reports = int(rep["rejected_reports"]) if rep else 0

    tier_info = compute_citizen_tier(accepted)
    used = int(rl["count"]) if rl else 0
    is_qa_unlimited = bool(citizen_username and citizen_username.strip().lower() in _get_unlimited_users())
    unlimited = bool(tier_info["unlimited"] or is_qa_unlimited)
    limit = -1 if unlimited else int(tier_info["daily_limit"])
    remaining = 999999 if unlimited else max(0, limit - used)
    if is_qa_unlimited:
        tier_info = {
            **tier_info,
            "badge": f"{tier_info['badge']} • Unlimited QA",
            "daily_limit": -1,
            "unlimited": True,
        }

    return {
        "daily_used": used,
        "daily_limit": limit,
        "daily_remaining": remaining,
        "unlimited": unlimited,
        "reputation_score": score,
        "points": points,
        "accepted_reports": accepted,
        "total_reports": total_reports,
        "rejected_reports": rejected_reports,
        "double_review_required": score < 50,
        **tier_info,
    }


def check_and_increment_rate_limit(fp: str, citizen_username: str | None = None) -> dict[str, Any]:
    """Enforce server-side tier daily limit and increment usage."""
    day = _today_ist()
    now = _now_iso()
    status_before = get_reporter_status(fp, citizen_username=citizen_username)
    key = f"citizen:{citizen_username}" if citizen_username else fp

    if not status_before["unlimited"] and status_before["daily_used"] >= status_before["daily_limit"]:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Daily reporting limit reached ({status_before['daily_limit']} reports/day for "
                f"{status_before['tier']} tier). Earn more accepted reports to unlock higher limits!"
            ),
        )

    with db_session() as conn:
        row = conn.execute(
            "SELECT count FROM daily_rate_limits WHERE fp = ? AND day = ?",
            (key, day),
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE daily_rate_limits SET count = count + 1 WHERE fp = ? AND day = ?",
                (key, day),
            )
        else:
            conn.execute(
                "INSERT INTO daily_rate_limits (fp, day, count) VALUES (?, ?, 1)",
                (key, day),
            )

        if citizen_username:
            conn.execute(
                "UPDATE citizens SET total_reports = total_reports + 1, updated_at = ? WHERE username = ?",
                (now, citizen_username),
            )
        else:
            rep = conn.execute("SELECT score FROM reporters WHERE fp = ?", (fp,)).fetchone()
            if rep:
                conn.execute(
                    "UPDATE reporters SET total_reports = total_reports + 1, updated_at = ? WHERE fp = ?",
                    (now, fp),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO reporters (fp, score, total_reports, rejected_reports, updated_at)
                    VALUES (?, 100, 1, 0, ?)
                    """,
                    (fp, now),
                )

    return get_reporter_status(fp, citizen_username=citizen_username)


def award_accepted_point(citizen_username: str) -> dict[str, Any] | None:
    """Award +1 accepted report and +1 point when an officer approves a citizen's report."""
    if not citizen_username:
        return None
    now = _now_iso()
    with db_session() as conn:
        conn.execute(
            """
            UPDATE citizens
            SET points = points + 1, accepted_reports = accepted_reports + 1, updated_at = ?
            WHERE username = ?
            """,
            (now, citizen_username),
        )
        row = conn.execute("SELECT accepted_reports, points FROM citizens WHERE username = ?", (citizen_username,)).fetchone()
    if not row:
        return None
    tier = compute_citizen_tier(int(row["accepted_reports"]))
    return {"points": int(row["points"]), "accepted_reports": int(row["accepted_reports"]), **tier}


def apply_rejection_penalty(fp: str, penalty: int = 10, citizen_username: str | None = None) -> int:
    """Deduct reputation score when a report is rejected; return new score."""
    now = _now_iso()
    new_score = 100
    with db_session() as conn:
        if citizen_username:
            cit = conn.execute("SELECT reputation_score FROM citizens WHERE username = ?", (citizen_username,)).fetchone()
            if cit:
                new_score = max(0, int(cit["reputation_score"]) - penalty)
                conn.execute(
                    """
                    UPDATE citizens
                    SET reputation_score = ?, rejected_reports = rejected_reports + 1, updated_at = ?
                    WHERE username = ?
                    """,
                    (new_score, now, citizen_username),
                )
                return new_score

        if not fp:
            return 100
        rep = conn.execute("SELECT score FROM reporters WHERE fp = ?", (fp,)).fetchone()
        if not rep:
            new_score = max(0, 100 - penalty)
            conn.execute(
                """
                INSERT INTO reporters (fp, score, total_reports, rejected_reports, updated_at)
                VALUES (?, ?, 1, 1, ?)
                """,
                (fp, new_score, now),
            )
            return new_score

        new_score = max(0, int(rep["score"]) - penalty)
        conn.execute(
            """
            UPDATE reporters
            SET score = ?, rejected_reports = rejected_reports + 1, updated_at = ?
            WHERE fp = ?
            """,
            (new_score, now, fp),
        )
        return new_score
