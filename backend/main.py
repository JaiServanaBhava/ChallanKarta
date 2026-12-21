"""ChallanKarta FastAPI application entry point."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import httpx
from pydantic import BaseModel, Field

from .ai_detector import AI_SCORE_BLOCK_THRESHOLD, inspect_metadata_for_ai
from .ai_engine import (
    analyze_live_frame,
    analyze_media_pipeline,
    apply_citizen_additional_note,
    build_vehicle_details,
    detect_vip_sticker,
    draft_challan_texts,
    get_ai_runtime_info,
    run_plate_ocr,
    verify_vip_sticker_plate,
    warm_up_models_async,
)
from .auth import (
    AuthCitizen,
    AuthUser,
    authenticate_user,
    create_access_token,
    ensure_district_access,
    get_citizen_by_identifier,
    get_citizen_by_username,
    get_current_citizen,
    get_current_user,
    get_optional_citizen,
    hash_password,
    require_uploader,
    verify_password,
)
from .database import (
    APP_DIR,
    CONFIG_DIR,
    DATA_DIR,
    DB_PATH,
    UPLOADS_DIR,
    db_session,
    ensure_directories,
    init_db,
    load_config_json,
    log_audit,
)
from .geo import (
    check_restricted_zone,
    find_nearby_petrol_and_tolls,
    find_nearest_police_station,
    fuse_location,
    haversine_meters,
    reverse_geocode,
)
from .notifier import (
    _load_notif_config,
    classify_sos_accident,
    dispatch_sos_notifications_bg,
    get_notification_status,
)
from .proximity import proximity_engine
from .ratelimit import (
    apply_rejection_penalty,
    award_accepted_point,
    build_reporter_fp,
    check_and_increment_rate_limit,
    get_reporter_status,
)
from .seed_data import seed_if_empty

IST = timezone(timedelta(hours=5, minutes=30))
FRONTEND_DIR = APP_DIR / "frontend"

VALID_REJECT_REASONS = {
    "blurry",
    "wrong_vehicle",
    "duplicate",
    "not_a_violation",
    "location_mismatch",
}


def _now_iso() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def get_lan_ip() -> str:
    """Detect active 192.168.x.x / LAN IPv4 address (never returns localhost unless offline fallback)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    try:
        _, _, ips = socket.gethostbyname_ex(socket.gethostname())
        for ip in ips:
            if ip.startswith("192.168.") or ip.startswith("10.") or ip.startswith("172."):
                return ip
    except Exception:
        pass
    return "127.0.0.1"


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        import anyio

        anyio.to_thread.current_default_thread_limiter().total_tokens = 48
    except Exception:
        pass
    ensure_directories()
    init_db()
    seed_if_empty()
    if not os.getenv("PYTEST_CURRENT_TEST"):
        warm_up_models_async()
    lan_ip = get_lan_ip()
    port = os.getenv("PORT", "8000")
    https_port = os.getenv("HTTPS_PORT", "8443")
    if not os.getenv("CHALLANKARTA_SILENCE_BOOT_BANNER"):
        print("=" * 64)
        print("  ChallanKarta Server Ready (HTTPS Default)")
        print(f"  Primary HTTPS URL : https://{lan_ip}:{https_port}")
        print(f"  HTTP Auto-Upgrade : http://{lan_ip}:{port} -> HTTPS")
        print(f"  Login / Register  : https://{lan_ip}:{https_port}/login")
        print(f"  Check Challan     : https://{lan_ip}:{https_port}/citizen")
        print(f"  Database File     : {DB_PATH}")
        print("=" * 64)
    yield


app = FastAPI(
    title="ChallanKarta — AP Citizen Traffic Violation Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=700)


def _get_effective_proto(request: Request) -> str:
    """Resolve HTTPS/HTTP cleanly across Cloudflare Tunnel (CF-Visitor / X-Forwarded-Proto) and local LAN."""
    cf_vis = request.headers.get("cf-visitor", "")
    if '"https"' in cf_vis.lower():
        return "https"
    return request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip().lower()


def _get_cloudflare_public_url() -> str:
    env_url = os.getenv("CHALLANKARTA_PUBLIC_URL", "").strip()
    if env_url:
        return env_url
    cf_file = DATA_DIR / "cloudflare_url.txt"
    if cf_file.exists():
        return cf_file.read_text(encoding="utf-8").strip()
    return ""


@app.middleware("http")
async def https_default_middleware(request: Request, call_next):
    """Redirect plain HTTP LAN traffic to HTTPS :8443 while allowing Cloudflare HTTPS proxies & loopback seamlessly."""
    proto = _get_effective_proto(request)
    host_raw = request.headers.get("host", request.url.netloc or "")
    host_only = host_raw.split(":")[0].lower()
    is_local_loopback = host_only in {"", "localhost", "127.0.0.1", "testserver"}
    is_cloudflare_host = host_only.endswith(".trycloudflare.com") or bool(request.headers.get("cf-ray"))
    force_https = os.getenv("CHALLANKARTA_FORCE_HTTPS", "") == "1"
    on_render = bool(os.getenv("RENDER", ""))

    if (force_https or on_render) and proto == "http" and not is_local_loopback:
        path = request.url.path
        if not path.startswith("/api/"):
            query = f"?{request.url.query}" if request.url.query else ""
            if on_render or is_cloudflare_host:
                target = f"https://{host_only}{path}{query}"
            else:
                https_port = os.getenv("HTTPS_PORT", "8443")
                target = f"https://{host_only}:{https_port}{path}{query}"
            return RedirectResponse(url=target, status_code=307)

    return await call_next(request)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch-all exception guard preventing raw server tracebacks from crashing responses."""
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Server handled an unexpected processing error safely. Please retry.",
            "path": request.url.path,
            "error_type": type(exc).__name__,
        },
    )

ensure_directories()
app.mount("/uploads", StaticFiles(directory=str(UPLOADS_DIR)), name="uploads")
app.mount("/config", StaticFiles(directory=str(CONFIG_DIR)), name="config")
if (FRONTEND_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR / "assets")), name="assets")


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=40)
    password: str = Field(min_length=6, max_length=128)
    name: str = Field(min_length=2, max_length=80)
    badge_id: str = Field(min_length=2, max_length=30)
    district: str = Field(min_length=2, max_length=40)
    email: str = Field(min_length=5, max_length=100)
    phone: str = Field(min_length=7, max_length=20)
    role: str = Field(default="OFFICER")


class LoginRequest(BaseModel):
    username: str
    password: str
    device_fp: str = "web-officer"
    cf_turnstile_token: str = ""


class CitizenLoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=40)
    password: str = Field(min_length=4, max_length=128)
    name: str = ""
    phone: str = ""
    district: str = "Kurnool"
    lat: float | None = None
    lng: float | None = None
    mode: str = "auto"  # "login" | "register" | "auto"
    cf_turnstile_token: str = ""


class CitizenForgotPasswordRequest(BaseModel):
    identifier: str = Field(min_length=3, max_length=60)
    new_password: str = Field(min_length=4, max_length=128)
    cf_turnstile_token: str = ""


class OfficerProfileUpdateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    badge_id: str = Field(min_length=2, max_length=30)
    district: str = Field(min_length=2, max_length=40)
    email: str = ""
    phone: str = ""
    hide_name_in_challan: bool = False


class CitizenLocationRequest(BaseModel):
    lat: float
    lng: float


TURNSTILE_TEST_SITE_KEY = "1x00000000000000000000AA"
TURNSTILE_TEST_SECRET_KEY = "1x0000000000000000000000000000000AA"


def _get_turnstile_keys() -> tuple[str, str]:
    site_key = os.getenv("TURNSTILE_SITE_KEY", "").strip() or TURNSTILE_TEST_SITE_KEY
    secret_key = os.getenv("TURNSTILE_SECRET_KEY", "").strip() or TURNSTILE_TEST_SECRET_KEY
    return site_key, secret_key


async def _verify_turnstile_token(token: str, remote_ip: str | None) -> bool:
    """Verify Cloudflare Turnstile response token via siteverify API."""
    _, secret_key = _get_turnstile_keys()
    if not token:
        return False
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.post(
                "https://challenges.cloudflare.com/turnstile/v0/siteverify",
                data={"secret": secret_key, "response": token, "remoteip": remote_ip or ""},
            )
            if resp.status_code == 200:
                return bool(resp.json().get("success"))
    except Exception:
        # Offline local dev fallback ONLY when using Cloudflare's official test secret key
        if secret_key == TURNSTILE_TEST_SECRET_KEY and len(token) >= 4:
            return True
    return False


class LocationUpdateRequest(BaseModel):
    lat: float
    lng: float
    accuracy_m: float | None = 15.0
    source: str = "manual"


class CitizenNoteRequest(BaseModel):
    note: str = Field(default="", max_length=280)


class BatchConfirmRequest(BaseModel):
    item_ids: list[str] = Field(default_factory=list)
    notes: dict[str, str] = Field(default_factory=dict)
    manual_review_only: bool = False


class ApproveRequest(BaseModel):
    plate_override: str | None = None
    all_locations: bool = False


class RejectRequest(BaseModel):
    reason: str
    all_locations: bool = False


class DefenceResolveRequest(BaseModel):
    decision: str  # CONFIRMED or REVOKED
    notes: str = ""
    all_locations: bool = False


# ---------------------------------------------------------------------------
# Frontend HTML Routes
# ---------------------------------------------------------------------------


def _serve_page(filename: str) -> FileResponse:
    path = FRONTEND_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Frontend page {filename} not found")
    return FileResponse(path)


@app.get("/", include_in_schema=False)
async def root_page():
    return _serve_page("dashboard.html")


@app.get("/capture", include_in_schema=False)
@app.get("/capture.html", include_in_schema=False)
async def capture_page():
    return _serve_page("capture.html")


@app.get("/login", include_in_schema=False)
@app.get("/login.html", include_in_schema=False)
async def login_page():
    return _serve_page("login.html")


@app.get("/dashboard", include_in_schema=False)
@app.get("/dashboard.html", include_in_schema=False)
async def dashboard_page():
    return _serve_page("dashboard.html")


@app.get("/review", include_in_schema=False)
@app.get("/review.html", include_in_schema=False)
async def review_page():
    return _serve_page("review.html")


@app.get("/citizen", include_in_schema=False)
@app.get("/lookup", include_in_schema=False)
@app.get("/citizen_lookup.html", include_in_schema=False)
async def citizen_lookup_page():
    return _serve_page("citizen_lookup.html")


@app.get("/defence", include_in_schema=False)
@app.get("/defence.html", include_in_schema=False)
async def defence_page():
    return _serve_page("defence.html")


@app.get("/challan", include_in_schema=False)
@app.get("/challan.html", include_in_schema=False)
async def challan_page():
    return _serve_page("challan.html")


@app.get("/vehicle", include_in_schema=False)
@app.get("/vehicle_check.html", include_in_schema=False)
async def vehicle_page():
    return _serve_page("vehicle_check.html")


@app.get("/sos", include_in_schema=False)
@app.get("/sos.html", include_in_schema=False)
async def sos_page():
    return _serve_page("sos.html")


@app.get("/petrofill", include_in_schema=False)
@app.get("/petrofill.html", include_in_schema=False)
async def petrofill_page():
    return _serve_page("petrofill.html")


@app.get("/radar", include_in_schema=False)
@app.get("/radar.html", include_in_schema=False)
async def radar_page():
    return _serve_page("radar.html")


@app.get("/manifest.webmanifest", include_in_schema=False)
async def pwa_manifest():
    return FileResponse(FRONTEND_DIR / "manifest.webmanifest", media_type="application/manifest+json")


@app.get("/sw.js", include_in_schema=False)
async def pwa_service_worker():
    return FileResponse(FRONTEND_DIR / "sw.js", media_type="application/javascript")


# ---------------------------------------------------------------------------
# Config & Geolocation Helpers
# ---------------------------------------------------------------------------


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "ChallanKarta", "lan_ip": get_lan_ip()}


@app.get("/api/server/info")
async def server_info(request: Request):
    """Return active LAN HTTP/HTTPS endpoints, Cloudflare Tunnel public HTTPS URL, weights & thread telemetry."""
    lan_ip = get_lan_ip()
    port = os.getenv("PORT", "8000")
    https_port = os.getenv("HTTPS_PORT", "8443")
    proto = _get_effective_proto(request)
    host_hdr = request.headers.get("host", "")
    cf_ray = request.headers.get("cf-ray", "")
    cf_ip = request.headers.get("cf-connecting-ip", "")
    cf_url = _get_cloudflare_public_url()
    if not cf_url and host_hdr.lower().endswith(".trycloudflare.com"):
        cf_url = f"https://{host_hdr}"
    on_render = bool(os.getenv("RENDER", ""))
    if on_render or host_hdr.lower().endswith(".trycloudflare.com") or cf_ray:
        https_url = f"https://{host_hdr}"
    else:
        https_url = f"https://{lan_ip}:{https_port}"
    return {
        "lan_ip": lan_ip,
        "lan_url": f"http://{lan_ip}:{port}",
        "https_lan_url": f"https://{lan_ip}:{https_port}",
        "cloudflare_url": cf_url,
        "cloudflare_integrated": True,
        "cf_active": bool(cf_ray or cf_url),
        "cf_connecting_ip": cf_ip,
        "default_url": cf_url or https_url,
        "protocol": proto,
        "db_path": str(DB_PATH),
        "uploads_dir": str(UPLOADS_DIR),
        "main_server_url": os.getenv("CHALLANKARTA_MAIN_SERVER_URL", ""),
        "threading": get_ai_runtime_info(),
        "notifications": get_notification_status(),
    }


@app.get("/api/vip/verify")
async def verify_vip_sticker_endpoint(
    plate: str = Query(..., min_length=4),
    sticker_type: str = Query(""),
):
    """Cross-verify an AP vehicle registration plate against the authorized MLA/MP/Official sticker registry."""
    return await asyncio.to_thread(verify_vip_sticker_plate, plate, sticker_type or None)


_RTO_MAP: dict[str, tuple[str, str]] = {
    "AP02": ("Andhra Pradesh", "Anantapur / Sri Sathya Sai RTO"),
    "AP03": ("Andhra Pradesh", "Tirupati / Chittoor RTO"),
    "AP04": ("Andhra Pradesh", "YSR Kadapa / Annamayya RTO"),
    "AP05": ("Andhra Pradesh", "Kakinada / Konaseema RTO"),
    "AP07": ("Andhra Pradesh", "Guntur / Palnadu / Bapatla RTO"),
    "AP09": ("Andhra Pradesh / Special Series", "State Secretariat / Assembly Pool"),
    "AP16": ("Andhra Pradesh", "Vijayawada (NTR) / Krishna RTO"),
    "AP21": ("Andhra Pradesh", "Kurnool / Nandyal RTO"),
    "AP26": ("Andhra Pradesh", "Nellore (SPSR) RTO"),
    "AP27": ("Andhra Pradesh", "Prakasam (Ongole) RTO"),
    "AP28": ("Andhra Pradesh", "Amalapuram (Konaseema) Series"),
    "AP30": ("Andhra Pradesh", "Srikakulam RTO"),
    "AP31": ("Andhra Pradesh", "Visakhapatnam / Anakapalli RTO"),
    "AP35": ("Andhra Pradesh", "Vizianagaram / Parvathipuram Manyam RTO"),
    "AP37": ("Andhra Pradesh", "Eluru / West Godavari RTO"),
    "AP39": ("Andhra Pradesh", "New Unified AP State RTO (East Godavari / State)"),
    "AP40": ("Andhra Pradesh", "AP Series (2024+ New Registrations)"),
    "TS": ("Telangana", "Telangana Transport RTO"),
    "KA": ("Karnataka", "Karnataka Transport RTO"),
    "TN": ("Tamil Nadu", "Tamil Nadu Transport RTO"),
    "MH": ("Maharashtra", "Maharashtra Transport RTO"),
    "OD": ("Odisha", "Odisha Transport RTO"),
}


@app.get("/api/vehicle/basic")
async def lookup_vehicle_basic_info(plate: str = Query(..., min_length=4)):
    """Return full non-PII vehicle details (make, model, year, fuel, insurance, state/RTO). Zero owner PII."""
    norm = re.sub(r"[^A-Z0-9]", "", plate.upper())
    if len(norm) < 4:
        raise HTTPException(status_code=400, detail="Enter a valid vehicle number (e.g. RJ14AB1234 or AP28AB1234).")
    return await asyncio.to_thread(build_vehicle_details, norm)


@app.post("/api/vehicle/ocr")
async def ocr_vehicle_plate_quick(
    file: UploadFile = File(...),
    sticker_hint: str = Form(""),
):
    """Extract & deblur vehicle plate + detect/verify MLA-MP sticker from image via Toll-Gate Wiener Deblur."""
    import cv2
    import numpy as np

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Image file is empty.")

    def _run() -> dict[str, Any]:
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Unable to decode image")
        plate, conf, deblur_meta = run_plate_ocr(img, [])
        deblur_meta.pop("best_crop", None)
        sticker_scan = detect_vip_sticker(img, [])
        detected_type = sticker_scan.get("sticker_type") or (sticker_hint.strip().upper() or None)
        sticker_check = verify_vip_sticker_plate(plate, detected_type)
        details = build_vehicle_details(plate) if plate != "UNREADABLE" else None
        return {
            "plate": plate,
            "plate_confidence": conf,
            "plate_deblur": deblur_meta,
            "vehicle_details": details,
            "sticker_scan": sticker_scan,
            "sticker_check": sticker_check,
        }

    try:
        return await asyncio.to_thread(_run)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not process plate photo: {exc}")


# ---------------------------------------------------------------------------
# Emergency SOS Dispatch, Nearby PetroFill / Toll Help & V2V Collision Radar
# ---------------------------------------------------------------------------

class ProximityBeaconRequest(BaseModel):
    device_id: str = Field(min_length=3, max_length=64)
    label: str = "Road User"
    lat: float
    lng: float
    speed_kmh: float = 0.0
    heading_deg: float = 0.0
    accuracy_m: float | None = None
    user_uid: str = ""


def _dispatch_sos_and_persist(sos_id: str, payload: dict[str, Any], media_abs: Path | None) -> None:
    """Background worker: sends real SMTP/SMS/optional Twilio AI call and updates DB with honest status."""
    try:
        results = dispatch_sos_notifications_bg(payload, media_abs=media_abs)
    except Exception as exc:
        err = {"status": "ERROR", "detail": str(exc)[:200]}
        results = {"email": {"channel": "email", **err}, "sms": {"channel": "sms", **err}, "voice_call": {"channel": "voice_call", **err}}
    try:
        with db_session() as conn:
            conn.execute(
                "UPDATE sos_alerts SET notification_status_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(results, ensure_ascii=False), _now_iso(), sos_id),
            )
    except Exception:
        pass


@app.post("/api/sos")
async def trigger_sos_dispatch(
    request: Request,
    background_tasks: BackgroundTasks,
    sos_type: str = Form("Accident"),
    description: str = Form(""),
    lat: float = Form(...),
    lng: float = Form(...),
    reporter_name: str = Form(""),
    reporter_phone: str = Form(""),
    file: UploadFile | None = File(None),
):
    """Receive Emergency SOS (GPS + Live Proof), classify with AI, highlight Toll/Pump aid, and dispatch SMTP/SMS/Voice."""
    cit = get_optional_citizen(request)
    uid = cit.user_uid if cit else ""
    rname = (reporter_name or (cit.name if cit else "") or "Citizen SOS Caller").strip()[:80]
    rphone = (reporter_phone or (cit.phone if cit else "") or "Anonymous").strip()[:24]

    sos_id = f"SOS-{datetime.now(IST).strftime('%Y%m%d')}-{uuid.uuid4().hex[:5].upper()}"
    media_url = ""
    media_type = "none"
    media_abs: Path | None = None
    if file and file.filename:
        ext = Path(file.filename).suffix.lower() or ".jpg"
        if ext not in {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm", ".mov"}:
            ext = ".jpg"
        fname = f"{sos_id}{ext}"
        media_abs = UPLOADS_DIR / "sos" / fname
        blob = await file.read()
        if blob:
            await asyncio.to_thread(media_abs.write_bytes, blob)
            media_url = f"/uploads/sos/{fname}"
            media_type = "video" if ext in {".mp4", ".webm", ".mov"} else "image"

    # Run geocoding, nearest station lookup & cached toll/pump scan concurrently
    geo, station, nearby = await asyncio.gather(
        asyncio.to_thread(reverse_geocode, lat, lng),
        asyncio.to_thread(find_nearest_police_station, lat, lng),
        asyncio.to_thread(find_nearby_petrol_and_tolls, lat, lng),
    )

    ai_analysis = await asyncio.to_thread(
        classify_sos_accident,
        sos_type=sos_type,
        description=description,
        address=geo["address"],
        district=geo["district"],
        lat=lat,
        lng=lng,
        reporter_phone=rphone,
        media_path=media_abs if (media_abs and media_abs.exists()) else None,
        media_type=media_type,
    )

    notif_cfg = _load_notif_config()
    initial_notifications = {
        "email": {
            "channel": "email",
            "status": "QUEUED" if notif_cfg["smtp"]["configured"] else "NOT_CONFIGURED",
            "detail": (
                f"Queued to {len(notif_cfg['smtp']['recipients'])} recipient(s) via {notif_cfg['smtp']['host']}"
                if notif_cfg["smtp"]["configured"]
                else "Set SMTP_HOST, SMTP_FROM, SMTP_USER, SMTP_PASS & SOS_ALERT_EMAILS (or config/notifications.json)."
            ),
        },
        "sms": {
            "channel": "sms",
            "status": "QUEUED" if notif_cfg["twilio"]["configured"] else "NOT_CONFIGURED",
            "detail": (
                "Queued via Twilio SMS"
                if notif_cfg["twilio"]["configured"]
                else "Configure Twilio credentials to enable SMS alerts."
            ),
        },
        "voice_call": {
            "channel": "voice_call",
            "status": (
                "BLOCKED_SAFETY"
                if re.sub(r"\D", "", notif_cfg["twilio"]["to_phone"]) in ("100", "101", "108", "112", "1033", "911")
                else ("QUEUED" if notif_cfg["twilio"]["configured"] else "NOT_CONFIGURED")
            ),
            "detail": (
                "Automated AI calls cannot directly dial public emergency shortcodes; use the one-tap Call button + AI Voice Briefing."
                if re.sub(r"\D", "", notif_cfg["twilio"]["to_phone"]) in ("100", "101", "108", "112", "1033", "911")
                else (
                    "Queued AI voice briefing call to configured SOS_ALERT_PHONE"
                    if notif_cfg["twilio"]["configured"]
                    else "One-tap direct dial + browser AI Voice Briefing ready; configure Twilio for automated desk calls."
                )
            ),
        },
    }

    nearest_toll = nearby.get("nearest_toll")
    nearest_pump = nearby.get("nearest_pump")
    toll_aid_note = nearby.get("toll_aid_note", "")
    map_url = f"https://www.openstreetmap.org/?mlat={round(lat, 6)}&mlon={round(lng, 6)}#map=16/{round(lat, 6)}/{round(lng, 6)}"

    now = _now_iso()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO sos_alerts (
                id, reporter_uid, reporter_name, reporter_phone, sos_type, description,
                lat, lng, district, address, media_path, media_type,
                dispatched_station, dispatched_contact, dispatched_unit, distance_km,
                ai_analysis_json, notification_status_json,
                status, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'DISPATCHED', ?, ?)
            """,
            (
                sos_id, uid, rname, rphone, sos_type.strip()[:40], description.strip()[:400],
                round(lat, 6), round(lng, 6), geo["district"], geo["address"],
                media_url, media_type, station["name"], station["staff_contact"],
                station["unit"], float(station["distance_km"]),
                json.dumps(ai_analysis, ensure_ascii=False),
                json.dumps(initial_notifications, ensure_ascii=False),
                now, now,
            ),
        )
        log_audit(
            conn,
            actor_id=None,
            actor_name=rname,
            actor_role="SOS_ALERT",
            device_fp=uid or "sos-device",
            action="SOS_DISPATCH",
            target_type="sos",
            target_id=sos_id,
            details={
                "sos_type": sos_type,
                "accident_type": ai_analysis.get("accident_type"),
                "severity": ai_analysis.get("severity"),
                "district": geo["district"],
                "station": station["name"],
                "distance_km": station["distance_km"],
            },
            created_at=now,
        )

    dispatch_payload = {
        "sos_id": sos_id,
        "sos_type": sos_type,
        "description": description.strip()[:400],
        "reporter_name": rname,
        "reporter_phone": rphone,
        "lat": round(lat, 6),
        "lng": round(lng, 6),
        "district": geo["district"],
        "address": geo["address"],
        "dispatched_station": station["name"],
        "distance_km": station["distance_km"],
        "ai_analysis": ai_analysis,
        "nearest_toll": nearest_toll,
        "nearest_pump": nearest_pump,
    }
    if notif_cfg["smtp"]["configured"] or notif_cfg["twilio"]["configured"]:
        background_tasks.add_task(_dispatch_sos_and_persist, sos_id, dispatch_payload, media_abs if (media_abs and media_abs.exists()) else None)

    return {
        "sos_id": sos_id,
        "status": "DISPATCHED",
        "sos_type": sos_type,
        "district": geo["district"],
        "address": geo["address"],
        "lat": round(lat, 6),
        "lng": round(lng, 6),
        "map_url": map_url,
        "media_path": media_url,
        "media_type": media_type,
        "dispatched_station": station["name"],
        "dispatched_unit": station["unit"],
        "dispatched_contact": station["staff_contact"],
        "emergency_helpline": station["phone"],
        "distance_km": station["distance_km"],
        "ai_analysis": ai_analysis,
        "recommended_services": ai_analysis["recommended_services"],
        "primary_dial_number": ai_analysis["primary_dial_number"],
        "voice_script_en": ai_analysis["voice_script_en"],
        "voice_script_te": ai_analysis["voice_script_te"],
        "nearest_toll": nearest_toll,
        "nearest_pump": nearest_pump,
        "toll_aid_note": toll_aid_note,
        "notifications": initial_notifications,
        "message": (
            f"SOS Dispatched! {ai_analysis['accident_type']} ({ai_analysis['severity']}) "
            f"logged for {station['name']} ({station['distance_km']} km away)."
        ),
    }


@app.get("/api/sos")
async def list_sos_alerts(
    current_user: Annotated[AuthUser, Depends(get_current_user)],
    all_locations: bool = Query(False),
):
    """Officer / Supervisor live feed of emergency SOS dispatches with AI analysis, proof & GPS."""
    where = "1=1"
    params: list[Any] = []
    if not (current_user.role == "SUPERVISOR" and all_locations):
        where = "LOWER(district) = LOWER(?)"
        params.append(current_user.district)
    with db_session() as conn:
        rows = conn.execute(
            f"SELECT * FROM sos_alerts WHERE {where} ORDER BY created_at DESC LIMIT 30",
            params,
        ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["ai_analysis"] = json.loads(d.pop("ai_analysis_json", "{}") or "{}")
        d["notifications"] = json.loads(d.pop("notification_status_json", "{}") or "{}")
        d["detected_violations"] = json.loads(d.pop("detected_violations_json", "[]") or "[]")
        items.append(d)
    return {"items": items}


@app.get("/api/sos/{sos_id}")
async def get_sos_alert_detail(sos_id: str):
    """Fetch full SOS receipt (AI incident type, dual violations, nearest toll/pump, channel status) for /sos?auto_id=..."""
    with db_session() as conn:
        row = conn.execute("SELECT * FROM sos_alerts WHERE id = ?", (sos_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="SOS alert not found")
    d = dict(row)
    ai_analysis = json.loads(d.pop("ai_analysis_json", "{}") or "{}")
    notifications = json.loads(d.pop("notification_status_json", "{}") or "{}")
    detected_violations = json.loads(d.pop("detected_violations_json", "[]") or "[]")
    lat = float(d.get("lat") or 16.5787)
    lng = float(d.get("lng") or 82.0061)
    nearby = await asyncio.to_thread(find_nearby_petrol_and_tolls, lat, lng)
    map_url = f"https://www.openstreetmap.org/?mlat={round(lat, 6)}&mlon={round(lng, 6)}#map=16/{round(lat, 6)}/{round(lng, 6)}"
    return {
        **d,
        "sos_id": d["id"],
        "map_url": map_url,
        "ai_analysis": ai_analysis,
        "recommended_services": ai_analysis.get("recommended_services") or [
            {"label": "Emergency 112", "phone": "112"},
            {"label": "Ambulance 108", "phone": "108"},
            {"label": "NHAI Toll Aid 1033", "phone": "1033"},
        ],
        "primary_dial_number": ai_analysis.get("primary_dial_number") or "112",
        "voice_script_en": ai_analysis.get("voice_script_en") or "",
        "voice_script_te": ai_analysis.get("voice_script_te") or "",
        "detected_violations": detected_violations or ai_analysis.get("detected_violations") or [],
        "nearest_toll": nearby.get("nearest_toll"),
        "nearest_pump": nearby.get("nearest_pump"),
        "toll_aid_note": nearby.get("toll_aid_note", ""),
        "notifications": notifications,
        "message": (
            f"SOS Dispatched! {ai_analysis.get('incident_type') or d.get('sos_type')} "
            f"({ai_analysis.get('severity', 'CRITICAL')}) logged for {d.get('dispatched_station')} ({d.get('distance_km')} km away)."
        ),
    }


@app.patch("/api/sos/{sos_id}/ack")
async def acknowledge_sos_alert(
    sos_id: str,
    current_user: Annotated[AuthUser, Depends(get_current_user)],
):
    """Officer acknowledges SOS emergency dispatch."""
    now = _now_iso()
    with db_session() as conn:
        row = conn.execute("SELECT * FROM sos_alerts WHERE id = ?", (sos_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="SOS alert not found")
        conn.execute(
            "UPDATE sos_alerts SET status = 'ACKNOWLEDGED', acknowledged_by = ?, updated_at = ? WHERE id = ?",
            (f"{current_user.name} ({current_user.badge_id})", now, sos_id),
        )
        updated = conn.execute("SELECT * FROM sos_alerts WHERE id = ?", (sos_id,)).fetchone()
    return dict(updated)


@app.get("/api/nearby/petrol-toll")
async def nearby_petrol_and_tolls(lat: float = Query(...), lng: float = Query(...), radius_m: int = Query(8000, ge=1000, le=30000)):
    """Find nearby petrol pumps & toll gates with contact helplines and fuel-aid answer."""
    return await asyncio.to_thread(find_nearby_petrol_and_tolls, lat, lng, radius_m)


@app.post("/api/proximity/beacon")
async def update_proximity_beacon(payload: ProximityBeaconRequest):
    """Track live multi-user positions via per-device & per-location worker threads, alerting at <= 1 km and escalating as users approach."""
    return await asyncio.to_thread(
        proximity_engine.update_beacon,
        device_id=payload.device_id,
        label=payload.label,
        lat=payload.lat,
        lng=payload.lng,
        speed_kmh=payload.speed_kmh,
        heading_deg=payload.heading_deg,
        accuracy_m=payload.accuracy_m,
        user_uid=payload.user_uid,
    )


@app.delete("/api/proximity/beacon/{device_id}")
async def remove_proximity_beacon(device_id: str):
    await asyncio.to_thread(proximity_engine.remove_beacon, device_id)
    return {"status": "removed"}


@app.get("/api/public/stats")
async def public_stats():
    """Aggregate public telemetry for live citizen portal charts and verified badges."""
    with db_session() as conn:
        total_reports = conn.execute("SELECT COUNT(*) FROM reports WHERE confirmed = 1").fetchone()[0]
        total_challans = conn.execute("SELECT COUNT(*) FROM challans").fetchone()[0]
        by_district = conn.execute(
            "SELECT district, COUNT(*) AS cnt FROM reports WHERE confirmed = 1 GROUP BY district ORDER BY cnt DESC LIMIT 6"
        ).fetchall()
        by_violation = conn.execute(
            "SELECT violation, COUNT(*) AS cnt FROM reports WHERE confirmed = 1 GROUP BY violation ORDER BY cnt DESC LIMIT 6"
        ).fetchall()
        avg_auth = conn.execute("SELECT ROUND(AVG(authenticity), 1) FROM reports WHERE confirmed = 1").fetchone()[0] or 85.0
    return {
        "total_reports": total_reports,
        "total_challans": total_challans,
        "avg_authenticity": avg_auth,
        "by_district": [dict(r) for r in by_district],
        "by_violation": [dict(r) for r in by_violation],
    }


@app.get("/api/config/violations")
async def get_violations_config():
    return load_config_json("violations.json")


@app.get("/api/config/districts")
async def get_districts_config():
    return load_config_json("districts.json")


@app.get("/api/config/zones")
async def get_zones_config():
    return load_config_json("zones.json")


@app.get("/api/geocode/reverse")
async def api_reverse_geocode(lat: float = Query(...), lng: float = Query(...)):
    return await asyncio.to_thread(reverse_geocode, lat, lng)


_IP_HINT_CACHE: dict[str, Any] = {"ts": 0.0, "lat": 16.5787, "lng": 82.0061, "city": "Amalapuram", "district": "Konaseema (Amalapuram)"}


@app.get("/api/location/ip-hint")
async def api_location_ip_hint(request: Request):
    """Fallback location hint for Desktop PCs without hardware GNSS/GPS."""
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    is_private = (not cf_ip) or cf_ip.startswith(("127.", "192.168.", "10.", "172."))
    now = time.time()
    if not is_private or (now - _IP_HINT_CACHE["ts"] > 600):
        target_url = f"http://ip-api.com/json/{cf_ip}?fields=status,lat,lon,city,regionName" if not is_private else "http://ip-api.com/json/?fields=status,lat,lon,city,regionName"
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.get(target_url)
                if r.status_code == 200:
                    j = r.json()
                    if j.get("status") == "success" and j.get("lat") and j.get("lon"):
                        geo = await asyncio.to_thread(reverse_geocode, float(j["lat"]), float(j["lon"]))
                        hint = {
                            "ts": now,
                            "lat": round(float(j["lat"]), 6),
                            "lng": round(float(j["lon"]), 6),
                            "city": j.get("city") or geo.get("district") or "Andhra Pradesh",
                            "district": geo.get("district") or j.get("regionName") or "Andhra Pradesh",
                            "address": geo.get("address") or j.get("city") or "Andhra Pradesh",
                            "source": "ip_geoip",
                            "accuracy_m": 1500,
                        }
                        if is_private:
                            _IP_HINT_CACHE.update(hint)
                        return hint
        except Exception:
            pass
    geo_def = await asyncio.to_thread(reverse_geocode, float(_IP_HINT_CACHE["lat"]), float(_IP_HINT_CACHE["lng"]))
    return {
        "lat": _IP_HINT_CACHE["lat"],
        "lng": _IP_HINT_CACHE["lng"],
        "city": _IP_HINT_CACHE["city"],
        "district": geo_def.get("district", _IP_HINT_CACHE["district"]),
        "address": geo_def.get("address", _IP_HINT_CACHE["city"]),
        "source": "server_region_fallback",
        "accuracy_m": 2500,
    }


@app.get("/api/reporter/status")
async def api_reporter_status(request: Request, device_fp: str | None = None):
    fp = build_reporter_fp(request, device_fp or request.headers.get("X-Device-FP"))
    cit = get_optional_citizen(request)
    cit_user = cit.username if cit else None
    return {"reporter_fp": fp, "citizen_username": cit_user, **get_reporter_status(fp, citizen_username=cit_user)}


# ---------------------------------------------------------------------------
# Citizen Media Upload & Background AI Pipeline
# ---------------------------------------------------------------------------


def _serialize_report_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["authenticity_flags"] = json.loads(d.pop("authenticity_flags_json", "[]") or "[]")
    d["extra_media"] = json.loads(d.pop("extra_media_json", "[]") or "[]")
    d["detections"] = json.loads(d.pop("detections_json", "[]") or "[]")
    d["sticker"] = json.loads(d.pop("sticker_json", "{}") or "{}")
    d["plate_deblur"] = json.loads(d.pop("plate_deblur_json", "{}") or "{}")
    d["vehicle_info"] = json.loads(d.pop("vehicle_info_json", "{}") or "{}")
    d["ela"] = json.loads(d.pop("ela_json", "{}") or "{}")
    d["audio_analysis"] = json.loads(d.pop("audio_analysis_json", "{}") or "{}")
    d["ai_detection"] = json.loads(d.pop("ai_detection_json", "{}") or "{}")
    d["evidence_decision"] = json.loads(d.pop("evidence_decision_json", "{}") or "{}")
    d["incident_analysis"] = json.loads(d.pop("incident_analysis_json", "{}") or "{}")
    d["auto_sos_id"] = str(d.get("auto_sos_id") or "")
    d["complaints"] = json.loads(d.pop("complaints_json", "[]") or "[]")
    d["is_ai_blocked"] = bool(d.get("is_ai_blocked") or d.get("status") == "AI_BLOCKED" or d["ai_detection"].get("submission_blocked"))
    d["ai_score"] = int(d.get("ai_score") or d["ai_detection"].get("ai_score") or 0)
    raw_valid = d.get("is_evidence_valid")
    d["is_evidence_valid"] = bool(
        (raw_valid if raw_valid is not None else 1)
        and not d["is_ai_blocked"]
        and d.get("status") != "INVALID_EVIDENCE"
    )
    d["invalid_reason"] = str(d.get("invalid_reason") or "")
    # STRICT NO-DATA RULE: Never expose image, plate, violation, or vehicle data for AI-blocked or invalid images!
    if d["is_ai_blocked"] or d.get("status") in ("AI_BLOCKED", "INVALID_EVIDENCE"):
        d["media_path"] = ""
        d["annotated_path"] = ""
        d["extra_media"] = []
        d["plate"] = ""
        d["violation"] = ""
        d["subtype"] = ""
        d["fine_section"] = ""
        d["fine_amount_inr"] = 0
        d["vehicle_type"] = ""
        d["vehicle_color"] = ""
        d["vehicle_make"] = ""
        d["person_count"] = 0
        d["helmet_status"] = ""
        d["description"] = ""
        d["detections"] = []
        d["plate_deblur"] = {}
        d["vehicle_info"] = {}
        d["complaints"] = []
    comps = d["complaints"]
    d["comparison_summary"] = {
        "total_vehicles": len(comps),
        "total_plates_detected": sum(1 for c in comps if c.get("plate_detected")),
        "eligible_count": sum(1 for c in comps if c.get("eligible_for_complaint")),
        "skipped_no_plate_count": sum(1 for c in comps if not c.get("plate_detected")),
        "deblurred_count": sum(1 for c in comps if (c.get("plate_deblur") or {}).get("deblur_applied")),
        "total_violations": sum(1 for c in comps if c.get("has_violation")),
    }
    return d


def _resolve_past_or_fallback_gps(
    *,
    citizen_username: str = "",
    reporter_uid: str = "",
    reporter_fp: str = "",
) -> tuple[float, float]:
    """Return user's last known GPS from DB (or AP default) so presentations never fail with Location Required."""
    try:
        with db_session() as conn:
            if citizen_username:
                row = conn.execute(
                    "SELECT lat, lng FROM citizens WHERE username = ? AND lat IS NOT NULL AND lng IS NOT NULL",
                    (citizen_username,),
                ).fetchone()
                if row:
                    return float(row["lat"]), float(row["lng"])
            if reporter_uid:
                row = conn.execute(
                    "SELECT lat, lng FROM reports WHERE reporter_uid = ? AND lat IS NOT NULL AND lng IS NOT NULL ORDER BY created_at DESC LIMIT 1",
                    (reporter_uid,),
                ).fetchone()
                if row:
                    return float(row["lat"]), float(row["lng"])
            if reporter_fp:
                row = conn.execute(
                    "SELECT lat, lng FROM reports WHERE reporter_fp = ? AND lat IS NOT NULL AND lng IS NOT NULL ORDER BY created_at DESC LIMIT 1",
                    (reporter_fp,),
                ).fetchone()
                if row:
                    return float(row["lat"]), float(row["lng"])
    except Exception:
        pass
    return 16.5787, 82.0061


def _run_analysis_bg(
    *,
    report_id: str,
    media_abs: Path,
    audio_abs: Path | None = None,
    device_lat: float | None,
    device_lng: float | None,
    device_accuracy_m: float | None,
    claimed_time: str | None,
    citizen_claimed: str,
    reporter_double_review: bool,
    client_metadata_hint: str = "",
    original_filename: str = "",
    auto_send_sos: bool = True,
    reporter_name: str = "Citizen Reporter",
    reporter_phone: str = "Anonymous",
    reporter_uid: str = "",
    fallback_lat: float | None = None,
    fallback_lng: float | None = None,
    is_live_capture: bool = False,
) -> None:
    def update_step(step_name: str) -> None:
        with db_session() as conn:
            conn.execute(
                "UPDATE reports SET analysis_step = ?, updated_at = ? WHERE id = ?",
                (step_name, _now_iso(), report_id),
            )

    try:
        res = analyze_media_pipeline(
            report_id=report_id,
            media_path=media_abs,
            audio_path=audio_abs,
            device_lat=device_lat,
            device_lng=device_lng,
            device_accuracy_m=device_accuracy_m,
            claimed_time=claimed_time,
            citizen_claimed=citizen_claimed,
            reporter_double_review=reporter_double_review,
            client_metadata_hint=client_metadata_hint,
            original_filename=original_filename,
            fallback_lat=fallback_lat,
            fallback_lng=fallback_lng,
            is_live_capture=is_live_capture,
            progress_cb=update_step,
        )
        loc = res["location"]
        inc = res.get("incident_analysis") or {}
        auto_sos_id = ""

        # AUTO-DISPATCH TO POLICE SOS + SMTP EMAIL whenever an emergency / hit-and-run / fire / disaster is detected!
        if (
            auto_send_sos
            and inc.get("auto_route_to_sos")
            and not res.get("is_ai_blocked")
        ):
            try:
                s_lat = float(loc["lat"] if loc.get("lat") is not None else (device_lat or 16.5787))
                s_lng = float(loc["lng"] if loc.get("lng") is not None else (device_lng or 82.0061))
                station = find_nearest_police_station(s_lat, s_lng)
                nearby = find_nearby_petrol_and_tolls(s_lat, s_lng)
                auto_sos_id = f"SOS-{datetime.now(IST).strftime('%Y%m%d')}-{uuid.uuid4().hex[:5].upper()}"
                media_rel = f"/uploads/media/{media_abs.name}"
                m_type = "video" if media_abs.suffix.lower() in {".mp4", ".webm", ".mov", ".avi", ".mkv"} else "image"
                viols = list(inc.get("detected_violations") or [])
                if res.get("violation_id") and res["violation_id"] not in ("unclassified_review", "rejected_ai", "rejected_invalid"):
                    if not any(v.get("id") == res["violation_id"] for v in viols):
                        viols.insert(0, {
                            "id": res["violation_id"],
                            "name": res.get("violation") or res["violation_id"],
                            "fine_section": res.get("fine_section") or "",
                            "fine_amount_inr": int(res.get("fine_amount_inr") or 0),
                        })
                notif_cfg = _load_notif_config()
                init_notifs = {
                    "email": {
                        "channel": "email",
                        "status": "QUEUED" if notif_cfg["smtp"]["configured"] else "NOT_CONFIGURED",
                        "detail": (
                            f"Auto-queued to {len(notif_cfg['smtp']['recipients'])} recipient(s) via {notif_cfg['smtp']['host']}"
                            if notif_cfg["smtp"]["configured"]
                            else "Set SMTP credentials in config/notifications.json or env vars for auto police email."
                        ),
                    },
                    "sms": {
                        "channel": "sms",
                        "status": "QUEUED" if notif_cfg["twilio"]["configured"] else "NOT_CONFIGURED",
                        "detail": "Auto-queued via Twilio SMS" if notif_cfg["twilio"]["configured"] else "Configure Twilio for SMS alerts.",
                    },
                    "voice_call": {
                        "channel": "voice_call",
                        "status": (
                            "BLOCKED_SAFETY"
                            if re.sub(r"\D", "", notif_cfg["twilio"]["to_phone"]) in ("100", "101", "108", "112", "1033", "911")
                            else ("QUEUED" if notif_cfg["twilio"]["configured"] else "NOT_CONFIGURED")
                        ),
                        "detail": "Use one-tap Call 112 + AI Voice Briefing on SOS page.",
                    },
                }
                now_sos = _now_iso()
                with db_session() as sconn:
                    sconn.execute(
                        """
                        INSERT INTO sos_alerts (
                            id, reporter_uid, reporter_name, reporter_phone, sos_type, description,
                            lat, lng, district, address, media_path, media_type,
                            dispatched_station, dispatched_contact, dispatched_unit, distance_km,
                            ai_analysis_json, notification_status_json, linked_report_id, detected_violations_json,
                            status, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'DISPATCHED', ?, ?)
                        """,
                        (
                            auto_sos_id, reporter_uid, reporter_name, reporter_phone,
                            str(inc.get("incident_type") or "Emergency Accident")[:40],
                            (citizen_claimed or inc.get("summary") or "")[:400],
                            round(s_lat, 6), round(s_lng, 6),
                            loc.get("district") or "Andhra Pradesh", loc.get("address") or "",
                            media_rel, m_type,
                            station["name"], station["staff_contact"], station["unit"], float(station["distance_km"]),
                            json.dumps(inc, ensure_ascii=False),
                            json.dumps(init_notifs, ensure_ascii=False),
                            report_id, json.dumps(viols, ensure_ascii=False),
                            now_sos, now_sos,
                        ),
                    )
                    log_audit(
                        sconn, actor_id=None, actor_name=reporter_name, actor_role="AUTO_SOS",
                        device_fp=reporter_uid or "auto-sos", action="AUTO_SOS_DISPATCH",
                        target_type="sos", target_id=auto_sos_id,
                        details={"report_id": report_id, "incident_type": inc.get("incident_type"), "severity": inc.get("severity"), "plate": res.get("plate")},
                        created_at=now_sos,
                    )
                if notif_cfg["smtp"]["configured"] or notif_cfg["twilio"]["configured"]:
                    _dispatch_sos_and_persist(
                        auto_sos_id,
                        {
                            "sos_id": auto_sos_id,
                            "sos_type": inc.get("incident_type") or "Emergency",
                            "description": citizen_claimed or inc.get("summary") or "",
                            "reporter_name": reporter_name,
                            "reporter_phone": reporter_phone,
                            "lat": round(s_lat, 6),
                            "lng": round(s_lng, 6),
                            "district": loc.get("district") or "Andhra Pradesh",
                            "address": loc.get("address") or "",
                            "dispatched_station": station["name"],
                            "distance_km": station["distance_km"],
                            "ai_analysis": inc,
                            "nearest_toll": nearby.get("nearest_toll"),
                            "nearest_pump": nearby.get("nearest_pump"),
                            "linked_report_id": report_id,
                            "plate": res.get("plate") or "",
                            "detected_violations": viols,
                        },
                        media_abs if media_abs.exists() else None,
                    )
            except Exception:
                auto_sos_id = ""

        now = _now_iso()
        with db_session() as conn:
            conn.execute(
                """
                UPDATE reports SET
                    plate = ?, violation = ?, violation_id = ?, subtype = ?,
                    fine_section = ?, fine_amount_inr = ?, confidence = ?,
                    authenticity = ?, authenticity_flags_json = ?,
                    lat = ?, lng = ?, accuracy_m = ?, location_source = ?,
                    location_tier = ?, location_confidence = ?, address = ?, district = ?,
                    annotated_path = ?, media_sha256 = ?, image_dhash = ?,
                    vehicle_type = ?, vehicle_color = ?, vehicle_make = ?,
                    person_count = ?, helmet_status = ?, incident_datetime = ?,
                    description = ?, detections_json = ?, citizen_claimed = ?,
                    inference_mode = ?, demo_banner = ?, analysis_step = ?,
                    zone_match = ?, sticker_json = ?, plate_deblur_json = ?, vehicle_info_json = ?,
                    ela_json = ?, audio_analysis_json = ?,
                    ai_score = ?, ai_detection_json = ?, is_ai_blocked = ?,
                    is_evidence_valid = ?, invalid_reason = ?, evidence_decision_json = ?,
                    incident_analysis_json = ?, auto_sos_id = ?,
                    complaints_json = ?, status = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    res["plate"],
                    res["violation"],
                    res["violation_id"],
                    res["subtype"],
                    res["fine_section"],
                    res["fine_amount_inr"],
                    res["confidence"],
                    res["authenticity"],
                    json.dumps(res["authenticity_flags"]),
                    loc["lat"],
                    loc["lng"],
                    loc["accuracy_m"],
                    loc["source"],
                    loc["tier"],
                    loc["location_confidence"],
                    loc["address"],
                    loc["district"],
                    res["annotated_path"],
                    res["media_sha256"],
                    res.get("image_dhash", ""),
                    res["vehicle_type"],
                    res["vehicle_color"],
                    res["vehicle_make"],
                    res["person_count"],
                    res["helmet_status"],
                    res["incident_datetime"],
                    res["description"],
                    json.dumps(res["detections"]),
                    res["citizen_claimed"],
                    res["inference_mode"],
                    res["demo_banner"],
                    "done",
                    res["zone_match"],
                    json.dumps(res.get("sticker") or {}),
                    json.dumps(res.get("plate_deblur") or {}),
                    json.dumps(res.get("vehicle_info") or {}),
                    json.dumps(res.get("ela") or {}),
                    json.dumps(res.get("audio_analysis") or {}),
                    int(res.get("ai_score", 0)),
                    json.dumps(res.get("ai_detection") or {}),
                    1 if res.get("is_ai_blocked") else 0,
                    1 if res.get("is_evidence_valid", True) else 0,
                    str(res.get("invalid_reason", "")),
                    json.dumps(res.get("evidence_decision") or {}),
                    json.dumps(inc, ensure_ascii=False),
                    auto_sos_id,
                    json.dumps(res.get("complaints") or []),
                    res["status"],
                    now,
                    report_id,
                ),
            )
    except Exception as exc:
        with db_session() as conn:
            conn.execute(
                """
                UPDATE reports
                SET analysis_step = 'error', analysis_error = ?, status = 'Review', updated_at = ?
                WHERE id = ?
                """,
                (str(exc)[:300], _now_iso(), report_id),
            )


@app.post("/api/reports/check-ai")
async def precheck_ai_image(
    file: UploadFile = File(...),
    client_metadata_hint: str = Form(""),
):
    """Ultra-fast (<25ms) AI-metadata pre-check when user selects/drops an image."""
    raw = await file.read()
    fname = file.filename or ""
    if not raw:
        return {"is_ai_image": False, "submission_blocked": False, "ai_score": 0, "reasons": []}
    meta = await asyncio.to_thread(
        inspect_metadata_for_ai,
        None,
        raw,
        client_metadata_hint,
        fname,
    )
    blocked = bool(meta["is_ai_generated"] or meta["is_ai_edited"])
    score = 98 if meta["is_ai_generated"] else (95 if meta["is_ai_edited"] else (28 if meta["has_photo_editor"] else 0))
    label = ""
    if meta["is_ai_generated"]:
        label = f"AI-Generated Image Detected ({meta['primary_source']})"
    elif meta["is_ai_edited"]:
        label = f"AI-Edited Image Detected ({meta['primary_source']})"
    elif meta["has_photo_editor"]:
        label = f"Edited Software Metadata Detected ({meta['primary_source']})"
    return {
        "is_ai_image": blocked,
        "submission_blocked": blocked,
        "ai_score": score,
        "threshold": AI_SCORE_BLOCK_THRESHOLD,
        "ai_label": label or "Metadata Clean — Full AI scan will run on Analyze",
        "ai_source": meta["primary_source"],
        "metadata_hits": [f"{h['provider']} ({h['token']})" for h in meta["hits"]],
    }


@app.post("/api/reports/analyze")
async def submit_for_analysis(
    request: Request,
    background_tasks: BackgroundTasks,
    uploader: Annotated[dict[str, str], Depends(require_uploader)],
    files: list[UploadFile] = File(...),
    audio: UploadFile | None = File(None),
    device_lat: float | None = Form(None),
    device_lng: float | None = Form(None),
    device_accuracy_m: float | None = Form(None),
    claimed_time: str | None = Form(None),
    citizen_claimed: str = Form(""),
    device_fp: str | None = Form(None),
    client_metadata_hint: str = Form(""),
    original_filename: str = Form(""),
    auto_send_sos: bool = Form(True),
    is_live_capture: bool = Form(False),
):
    """Upload 1-5 media files (+ optional audio) — requires authenticated login."""
    if not files:
        raise HTTPException(status_code=400, detail="At least one photo or video file is required.")
    if len(files) > 5:
        raise HTTPException(status_code=400, detail="Maximum 5 evidence files allowed per submission.")

    fp = build_reporter_fp(request, device_fp or request.headers.get("X-Device-FP"))
    cit_user = uploader.get("citizen_username", "")
    reporter_uid = uploader.get("user_uid", "")
    rate_info = check_and_increment_rate_limit(fp, citizen_username=cit_user or None)

    report_id = f"RPT-{datetime.now(IST).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    saved_rel_paths: list[str] = []
    primary_abs: Path | None = None
    primary_type = "image"
    primary_orig_name = original_filename.strip() or (files[0].filename or "")

    async def _save_upload_file(idx: int, upload: UploadFile) -> tuple[int, Path, str, str] | None:
        ext = Path(upload.filename or "evidence.jpg").suffix.lower() or ".jpg"
        if ext not in {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".webm", ".mov", ".avi", ".mkv"}:
            ext = ".jpg"
        fname = f"{report_id}_{idx}{ext}"
        abs_path = UPLOADS_DIR / "media" / fname
        data = await upload.read()
        if not data:
            return None
        await asyncio.to_thread(abs_path.write_bytes, data)
        ftype = "video" if ext in {".mp4", ".webm", ".mov", ".avi", ".mkv"} else "image"
        return idx, abs_path, f"/uploads/media/{fname}", ftype

    saved_items = await asyncio.gather(*(_save_upload_file(idx, up) for idx, up in enumerate(files)))
    for item in sorted((x for x in saved_items if x is not None), key=lambda x: x[0]):
        idx, abs_path, rel_url, ftype = item
        saved_rel_paths.append(rel_url)
        if primary_abs is None:
            primary_abs = abs_path
            primary_type = ftype

    if primary_abs is None:
        raise HTTPException(status_code=400, detail="Uploaded media file was empty.")

    audio_url = ""
    audio_abs_path: Path | None = None
    if audio and audio.filename:
        aext = Path(audio.filename).suffix.lower() or ".webm"
        aname = f"{report_id}_audio{aext}"
        aabs = UPLOADS_DIR / "audio" / aname
        adata = await audio.read()
        if adata:
            await asyncio.to_thread(aabs.write_bytes, adata)
            audio_url = f"/uploads/audio/{aname}"
            audio_abs_path = aabs

    fb_lat, fb_lng = _resolve_past_or_fallback_gps(
        citizen_username=cit_user,
        reporter_uid=reporter_uid,
        reporter_fp=fp,
    )
    eff_lat = device_lat if device_lat is not None else fb_lat
    eff_lng = device_lng if device_lng is not None else fb_lng

    now = _now_iso()
    with db_session() as conn:
        conn.execute(
            """
            INSERT INTO reports (
                id, media_path, extra_media_json, audio_path, media_type,
                lat, lng, accuracy_m, citizen_claimed, analysis_step,
                confirmed, status, reporter_fp, citizen_username, reporter_uid, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'uploading', 0, 'PROCESSING', ?, ?, ?, ?, ?)
            """,
            (
                report_id,
                saved_rel_paths[0],
                json.dumps(saved_rel_paths[1:]),
                audio_url,
                primary_type,
                eff_lat,
                eff_lng,
                device_accuracy_m or (150.0 if device_lat is None else None),
                citizen_claimed.strip(),
                fp,
                cit_user,
                reporter_uid,
                now,
                now,
            ),
        )

    background_tasks.add_task(
        _run_analysis_bg,
        report_id=report_id,
        media_abs=primary_abs,
        audio_abs=audio_abs_path,
        device_lat=device_lat,
        device_lng=device_lng,
        device_accuracy_m=device_accuracy_m,
        claimed_time=claimed_time,
        citizen_claimed=citizen_claimed.strip(),
        reporter_double_review=bool(rate_info.get("double_review_required")),
        client_metadata_hint=client_metadata_hint[:16000],
        original_filename=primary_orig_name[:200],
        auto_send_sos=bool(auto_send_sos),
        reporter_name=(uploader.get("name") or "Citizen Reporter")[:80],
        reporter_phone=(uploader.get("phone") or "Anonymous")[:24],
        reporter_uid=reporter_uid,
        fallback_lat=fb_lat,
        fallback_lng=fb_lng,
        is_live_capture=bool(is_live_capture),
    )

    return {
        "report_id": report_id,
        "status": "PROCESSING",
        "analysis_step": "uploading",
        "reporter_uid": reporter_uid,
        "rate_limit": rate_info,
    }


@app.get("/api/reports/{report_id}/status")
@app.get("/api/status/{report_id}")
async def get_report_analysis_status(report_id: str):
    """Poll background analysis step and retrieve Zero-Touch pre-filled report."""
    with db_session() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Report not found")
    return _serialize_report_row(row)


@app.patch("/api/reports/{report_id}/location")
async def update_report_location(
    report_id: str,
    payload: LocationUpdateRequest,
    _uploader: Annotated[dict[str, str], Depends(require_uploader)],
):
    """Update report coordinates (after enabling GPS or dragging Leaflet pin) and re-geocode."""
    with db_session() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Report not found")
        report = _serialize_report_row(row)

    geo = await asyncio.to_thread(reverse_geocode, payload.lat, payload.lng)
    zone = geo.get("zone")
    zone_match = zone["name"] if zone else ""
    new_tier = report["location_tier"] if report["location_tier"] == "A" else ("B" if payload.source == "device" else "B")
    new_conf = "high" if new_tier == "A" else "medium"
    flags = list(report.get("authenticity_flags", []))
    new_auth = int(report["authenticity"])

    if report["location_tier"] == "D":
        new_auth = min(100, new_auth + 25)
        flags = [f for f in flags if "No GPS evidence" not in f and f != "verify carefully"]
        flags.append(f"Location confirmed via {payload.source} pin")
        if new_auth < 70:
            flags.append("verify carefully")

    new_conf_score = float(report["confidence"])
    if zone and report["violation_id"] in zone.get("applicable_violations", []):
        new_conf_score = min(0.95, max(new_conf_score, 0.85))
        if not any(zone["name"] in f for f in flags):
            flags.append(f"GPS inside configured zone: {zone['name']}")

    new_status = report["status"]
    if new_status == "NEEDS_LOCATION":
        if new_auth < 70:
            new_status = "Verify"
        elif report.get("citizen_claimed") or report["violation_id"] == "unclassified_review":
            new_status = "Review"
        elif new_conf_score >= 0.95:
            new_status = "Fast-track"
        else:
            new_status = "Review"

    with db_session() as conn:
        conn.execute(
            """
            UPDATE reports SET
                lat = ?, lng = ?, accuracy_m = ?, location_source = ?,
                location_tier = ?, location_confidence = ?, address = ?, district = ?,
                zone_match = ?, authenticity = ?, authenticity_flags_json = ?,
                confidence = ?, status = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                round(payload.lat, 6),
                round(payload.lng, 6),
                payload.accuracy_m,
                payload.source,
                new_tier,
                new_conf,
                geo["address"],
                geo["district"],
                zone_match,
                new_auth,
                json.dumps(flags),
                round(new_conf_score, 3),
                new_status,
                _now_iso(),
                report_id,
            ),
        )
        updated = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    return _serialize_report_row(updated)


@app.patch("/api/reports/{report_id}/note")
async def update_post_upload_note(
    report_id: str,
    payload: CitizenNoteRequest,
    uploader: Annotated[dict[str, str], Depends(require_uploader)],
):
    """Save optional citizen additional info after AI upload/verification without tampering with locked AI detections."""
    with db_session() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Report not found")
        updates = apply_citizen_additional_note(dict(row), payload.note)
        set_cols = ", ".join(f"{k} = ?" for k in updates.keys())
        vals = list(updates.values()) + [_now_iso(), report_id]
        conn.execute(f"UPDATE reports SET {set_cols}, updated_at = ? WHERE id = ?", vals)
        updated = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    return _serialize_report_row(updated)


@app.post("/api/reports/{report_id}/confirm")
async def confirm_zero_touch_report(
    report_id: str,
    uploader: Annotated[dict[str, str], Depends(require_uploader)],
    manual_review_only: bool = Query(False),
):
    """One-tap citizen confirmation submitting report into the officer queue (hard-blocks AI images & video-required checks)."""
    with db_session() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Report not found")
        ai_det = json.loads(row["ai_detection_json"] or "{}") if "ai_detection_json" in row.keys() else {}
        ai_score = int(row["ai_score"] or ai_det.get("ai_score") or 0) if "ai_score" in row.keys() else 0
        is_blocked = bool(
            (row["is_ai_blocked"] if "is_ai_blocked" in row.keys() else 0)
            or row["status"] == "AI_BLOCKED"
            or ai_det.get("submission_blocked")
            or ai_score >= AI_SCORE_BLOCK_THRESHOLD
        )
        if is_blocked:
            label = ai_det.get("ai_label") or f"AI-Generated / AI-Edited Image (AI Score {ai_score}/100)"
            raise HTTPException(
                status_code=403,
                detail=f"Submission blocked: {label}. Edited or AI-generated images (ChatGPT/Gemini/GPT/etc.) cannot be submitted.",
            )
        is_invalid = (row["status"] == "INVALID_EVIDENCE") or (
            "is_evidence_valid" in row.keys() and row["is_evidence_valid"] == 0
        )
        if is_invalid:
            reason = (row["invalid_reason"] if "invalid_reason" in row.keys() else "") or "Vehicle, human/rider, and readable number plate are required."
            raise HTTPException(status_code=400, detail=f"Submission blocked: {reason}")
        if row["lat"] is None or row["lng"] is None or row["location_tier"] == "D" or row["status"] == "NEEDS_LOCATION":
            raise HTTPException(
                status_code=400,
                detail="Location is mandatory evidence. Please enable GPS or confirm pin on map before submitting.",
            )
        ev_dec = json.loads(row["evidence_decision_json"] or "{}") if "evidence_decision_json" in row.keys() else {}
        needs_video = bool(row["status"] == "NEEDS_MORE_EVIDENCE" or ev_dec.get("request_video"))
        if needs_video and not manual_review_only:
            msg = " ".join(ev_dec.get("evidence_reasons") or []) or "More evidence required — please upload a 5–10s video clip."
            raise HTTPException(
                status_code=409,
                detail=f"NEEDS_MORE_EVIDENCE: {msg}",
            )
        now = _now_iso()
        conn.execute(
            "UPDATE reports SET confirmed = 1, updated_at = ? WHERE id = ?",
            (now, report_id),
        )
        log_audit(
            conn,
            actor_id=None,
            actor_name=uploader.get("name") or "Citizen Reporter",
            actor_role=uploader.get("role") or "CITIZEN",
            device_fp=row["reporter_fp"],
            action="CITIZEN_SUBMIT_MANUAL_REVIEW" if (needs_video and manual_review_only) else "CITIZEN_SUBMIT",
            target_type="report",
            target_id=report_id,
            details={
                "district": row["district"],
                "status": row["status"],
                "plate": row["plate"],
                "manual_review_only": bool(needs_video and manual_review_only),
                "user_uid": uploader.get("user_uid", ""),
            },
            created_at=now,
        )
        updated = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
    return _serialize_report_row(updated)


@app.post("/api/reports/{report_id}/confirm-multiple")
async def confirm_multiple_complaints(
    report_id: str,
    payload: BatchConfirmRequest,
    uploader: Annotated[dict[str, str], Depends(require_uploader)],
):
    """Submit multiple complaints from ONE image — strictly ONLY for items with a detected number plate."""
    with db_session() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Report not found")
        base = dict(row)

        ai_det = json.loads(base.get("ai_detection_json") or "{}")
        ai_score = int(base.get("ai_score") or ai_det.get("ai_score") or 0)
        if base.get("is_ai_blocked") or base.get("status") == "AI_BLOCKED" or ai_det.get("submission_blocked") or ai_score >= AI_SCORE_BLOCK_THRESHOLD:
            label = ai_det.get("ai_label") or f"AI-Generated / AI-Edited Image (AI Score {ai_score}/100)"
            raise HTTPException(
                status_code=403,
                detail=f"Submission blocked: {label}. Edited or AI-generated images cannot be submitted.",
            )
        if base.get("status") == "INVALID_EVIDENCE" or base.get("is_evidence_valid") == 0:
            raise HTTPException(
                status_code=400,
                detail=base.get("invalid_reason") or "Submission blocked: vehicle, human/rider, and readable number plate are required.",
            )
        ev_dec = json.loads(base.get("evidence_decision_json") or "{}")
        if (base.get("status") == "NEEDS_MORE_EVIDENCE" or ev_dec.get("request_video")) and not payload.manual_review_only:
            msg = " ".join(ev_dec.get("evidence_reasons") or []) or "More evidence required — please upload a 5–10s video clip."
            raise HTTPException(status_code=409, detail=f"NEEDS_MORE_EVIDENCE: {msg}")

        if base["lat"] is None or base["lng"] is None or base["location_tier"] == "D" or base["status"] == "NEEDS_LOCATION":
            raise HTTPException(
                status_code=400,
                detail="Location is mandatory evidence. Please enable GPS or confirm pin on map before submitting.",
            )

        complaints = json.loads(base.get("complaints_json") or "[]")
        if not complaints:
            raise HTTPException(status_code=400, detail="No vehicle comparison items found for this report.")

        requested = {str(x).strip().upper() for x in (payload.item_ids or []) if str(x).strip()}
        chosen = []
        skipped_no_plate = []
        for it in complaints:
            iid = str(it.get("item_id", "")).upper()
            if requested and iid not in requested:
                continue
            plate_ok = bool(it.get("plate_detected") and it.get("plate") and it.get("plate") != "UNREADABLE")
            if not plate_ok:
                skipped_no_plate.append({"item_id": it.get("item_id"), "vehicle_type": it.get("vehicle_type"), "reason": "No number plate detected"})
                continue
            chosen.append(it)

        if not chosen:
            raise HTTPException(
                status_code=400,
                detail="Only complaints with a detected readable number plate can be submitted.",
            )

        now = _now_iso()
        submitted_ids: list[str] = []
        submitted_reports: list[dict[str, Any]] = []

        for idx, it in enumerate(chosen):
            item_note = (payload.notes.get(it.get("item_id", "")) or base.get("citizen_claimed") or "").strip()[:280]
            v_info = it.get("vehicle_info") or build_vehicle_details(
                it["plate"], observed_type=it.get("vehicle_type"), observed_color=it.get("vehicle_color"), observed_make=it.get("vehicle_make")
            )
            desc = (
                f"A {str(it.get('vehicle_color') or 'unknown').lower()} {str(it.get('vehicle_type') or 'vehicle').lower()} "
                f"bearing registration {it['plate']} was detected for '{it.get('violation')}' in {base['district']} district."
                + (f"\nCitizen note: \"{item_note}\"" if item_note else "")
                + f"\n(Multi-complaint batch {report_id}, item {it.get('item_id')})"
            )
            if idx == 0:
                target_id = report_id
                conn.execute(
                    """
                    UPDATE reports SET
                        plate = ?, violation = ?, violation_id = ?, fine_section = ?, fine_amount_inr = ?,
                        confidence = ?, vehicle_type = ?, vehicle_color = ?, vehicle_make = ?,
                        person_count = ?, helmet_status = ?, description = ?,
                        plate_deblur_json = ?, vehicle_info_json = ?, sticker_json = ?,
                        citizen_claimed = ?, batch_id = ?, confirmed = 1, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        it["plate"],
                        it["violation"],
                        it.get("violation_id", "unclassified_review"),
                        it.get("fine_section", ""),
                        int(it.get("fine_amount_inr", 0)),
                        float(it.get("confidence", base["confidence"])),
                        it.get("vehicle_type", "Vehicle"),
                        it.get("vehicle_color", "Unknown"),
                        it.get("vehicle_make", "Unknown"),
                        int(it.get("person_count", 0)),
                        it.get("helmet_status", "Unknown"),
                        desc,
                        json.dumps(it.get("plate_deblur") or {}),
                        json.dumps(v_info),
                        json.dumps(it.get("sticker") or {}),
                        item_note,
                        report_id,
                        now,
                        target_id,
                    ),
                )
            else:
                target_id = f"{report_id}-{it.get('item_id', f'V{idx+1}')}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO reports (
                        id, plate, violation, violation_id, subtype, fine_section, fine_amount_inr,
                        confidence, authenticity, authenticity_flags_json,
                        lat, lng, accuracy_m, location_source, location_tier, location_confidence,
                        address, district, media_path, annotated_path, extra_media_json, audio_path,
                        media_type, media_sha256, image_dhash,
                        vehicle_type, vehicle_color, vehicle_make, person_count, helmet_status,
                        incident_datetime, description, detections_json, citizen_claimed,
                        inference_mode, demo_banner, analysis_step, analysis_error, zone_match,
                        sticker_json, plate_deblur_json, vehicle_info_json, ela_json, audio_analysis_json,
                        ai_score, ai_detection_json, is_ai_blocked, complaints_json, batch_id,
                        confirmed, status, reject_reason, reporter_fp, citizen_username, reporter_uid,
                        created_at, updated_at
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?,
                        ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?,
                        ?, ?, ?,
                        ?, ?, ?, ?, ?,
                        ?, ?, ?, ?,
                        ?, ?, 'done', '', ?,
                        ?, ?, ?, ?, ?,
                        ?, ?, 0, ?, ?,
                        1, ?, '', ?, ?, ?,
                        ?, ?
                    )
                    """,
                    (
                        target_id,
                        it["plate"],
                        it["violation"],
                        it.get("violation_id", "unclassified_review"),
                        base.get("subtype", ""),
                        it.get("fine_section", ""),
                        int(it.get("fine_amount_inr", 0)),
                        float(it.get("confidence", base["confidence"])),
                        int(base["authenticity"]),
                        base.get("authenticity_flags_json", "[]"),
                        base["lat"],
                        base["lng"],
                        base["accuracy_m"],
                        base["location_source"],
                        base["location_tier"],
                        base["location_confidence"],
                        base["address"],
                        base["district"],
                        base["media_path"],
                        base["annotated_path"],
                        base.get("extra_media_json", "[]"),
                        base.get("audio_path", ""),
                        base.get("media_type", "image"),
                        base.get("media_sha256", ""),
                        base.get("image_dhash", ""),
                        it.get("vehicle_type", "Vehicle"),
                        it.get("vehicle_color", "Unknown"),
                        it.get("vehicle_make", "Unknown"),
                        int(it.get("person_count", 0)),
                        it.get("helmet_status", "Unknown"),
                        base.get("incident_datetime", ""),
                        desc,
                        base.get("detections_json", "[]"),
                        item_note,
                        base.get("inference_mode", "LOCAL"),
                        base.get("demo_banner", ""),
                        base.get("zone_match", ""),
                        json.dumps(it.get("sticker") or {}),
                        json.dumps(it.get("plate_deblur") or {}),
                        json.dumps(v_info),
                        base.get("ela_json", "{}"),
                        base.get("audio_analysis_json", "{}"),
                        ai_score,
                        base.get("ai_detection_json", "{}"),
                        base.get("complaints_json", "[]"),
                        report_id,
                        base["status"],
                        base.get("reporter_fp", ""),
                        base.get("citizen_username", ""),
                        base.get("reporter_uid", ""),
                        now,
                        now,
                    ),
                )

            log_audit(
                conn,
                actor_id=None,
                actor_name=uploader.get("name") or "Citizen Reporter",
                actor_role=uploader.get("role") or "CITIZEN",
                device_fp=base.get("reporter_fp", ""),
                action="CITIZEN_MULTI_SUBMIT",
                target_type="report",
                target_id=target_id,
                details={
                    "batch_id": report_id,
                    "item_id": it.get("item_id"),
                    "plate": it["plate"],
                    "violation": it["violation"],
                    "district": base["district"],
                },
                created_at=now,
            )
            r_row = conn.execute("SELECT * FROM reports WHERE id = ?", (target_id,)).fetchone()
            if r_row:
                submitted_ids.append(target_id)
                submitted_reports.append(_serialize_report_row(r_row))

    return {
        "batch_id": report_id,
        "created_count": len(submitted_ids),
        "submitted_ids": submitted_ids,
        "submitted_reports": submitted_reports,
        "skipped_no_plate": skipped_no_plate,
    }


# ---------------------------------------------------------------------------
# Auth Routes (JWT + bcrypt + Role/District/Device FP)
# ---------------------------------------------------------------------------


@app.get("/api/auth/turnstile-config")
async def get_turnstile_config():
    site_key, _ = _get_turnstile_keys()
    return {
        "site_key": site_key,
        "test_mode": site_key == TURNSTILE_TEST_SITE_KEY,
    }


@app.post("/api/auth/register", status_code=201)
async def register_officer(
    payload: RegisterRequest,
    current_user: Annotated[AuthUser, Depends(get_current_user)],
):
    """Restricted: Only an authenticated SUPERVISOR can provision new officer accounts."""
    if current_user.role != "SUPERVISOR":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public self-registration is disabled. Contact a Supervisor to provision officer accounts.",
        )
    role = payload.role.upper()
    if role not in ("OFFICER", "SUPERVISOR"):
        raise HTTPException(status_code=400, detail="Role must be OFFICER or SUPERVISOR")

    now = _now_iso()
    with db_session() as conn:
        exists = conn.execute(
            "SELECT id FROM users WHERE username = ?", (payload.username.strip(),)
        ).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail="Username already registered")
        cur = conn.execute(
            """
            INSERT INTO users (username, password_hash, name, badge_id, district, email, phone, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload.username.strip(),
                hash_password(payload.password),
                payload.name.strip(),
                payload.badge_id.strip(),
                payload.district.strip(),
                payload.email.strip(),
                payload.phone.strip(),
                role,
                now,
            ),
        )
        user_id = cur.lastrowid
    return {
        "id": user_id,
        "username": payload.username.strip(),
        "name": payload.name.strip(),
        "badge_id": payload.badge_id.strip(),
        "district": payload.district.strip(),
        "role": role,
    }


@app.post("/api/auth/login")
async def login_officer(request: Request, payload: LoginRequest):
    client_ip = request.client.host if request.client else None
    captcha_ok = await _verify_turnstile_token(payload.cf_turnstile_token.strip(), client_ip)
    if not captcha_ok:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cloudflare Turnstile verification failed. Please complete the CAPTCHA check.",
        )

    user = await asyncio.to_thread(authenticate_user, payload.username.strip(), payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
        )
    device_fp = (payload.device_fp or "web-officer").strip()[:64]
    token = create_access_token(
        {
            "sub": user["username"],
            "uid": user["id"],
            "role": user["role"],
            "district": user["district"],
            "badge_id": user["badge_id"],
            "device_fp": device_fp,
        }
    )
    with db_session() as conn:
        log_audit(
            conn,
            actor_id=user["id"],
            actor_name=user["name"],
            actor_role=user["role"],
            device_fp=device_fp,
            action="LOGIN",
            target_type="user",
            target_id=str(user["id"]),
            details={"district": user["district"]},
            created_at=_now_iso(),
        )
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": user["id"],
            "user_uid": user.get("user_uid", ""),
            "username": user["username"],
            "name": user["name"],
            "badge_id": user["badge_id"],
            "district": user["district"],
            "email": user["email"],
            "phone": user["phone"],
            "role": user["role"],
            "hide_name_in_challan": bool(user.get("hide_name_in_challan", 0)),
            "device_fp": device_fp,
        },
    }


@app.patch("/api/officer/profile")
async def update_officer_profile(
    payload: OfficerProfileUpdateRequest,
    current_user: Annotated[AuthUser, Depends(get_current_user)],
):
    """Allow logged-in official to set their Name, Badge ID, District, Contact & Challan Privacy Toggle."""
    now = _now_iso()
    with db_session() as conn:
        conn.execute(
            """
            UPDATE users
            SET name = ?, badge_id = ?, district = ?, email = ?, phone = ?, hide_name_in_challan = ?
            WHERE id = ?
            """,
            (
                payload.name.strip(),
                payload.badge_id.strip(),
                payload.district.strip(),
                payload.email.strip() or current_user.email,
                payload.phone.strip() or current_user.phone,
                1 if payload.hide_name_in_challan else 0,
                current_user.id,
            ),
        )
        log_audit(
            conn,
            actor_id=current_user.id,
            actor_name=payload.name.strip(),
            actor_role=current_user.role,
            device_fp=current_user.device_fp,
            action="UPDATE_OFFICER_PROFILE",
            target_type="user",
            target_id=str(current_user.id),
            details={"district": payload.district.strip(), "hide_name_in_challan": payload.hide_name_in_challan},
            created_at=now,
        )
        updated = conn.execute("SELECT * FROM users WHERE id = ?", (current_user.id,)).fetchone()

    new_token = create_access_token(
        {
            "sub": updated["username"],
            "uid": updated["id"],
            "role": updated["role"],
            "district": updated["district"],
            "badge_id": updated["badge_id"],
            "device_fp": current_user.device_fp,
        }
    )
    return {
        "access_token": new_token,
        "user": {
            "id": updated["id"],
            "user_uid": updated["user_uid"],
            "username": updated["username"],
            "name": updated["name"],
            "badge_id": updated["badge_id"],
            "district": updated["district"],
            "email": updated["email"],
            "phone": updated["phone"],
            "role": updated["role"],
            "hide_name_in_challan": bool(updated["hide_name_in_challan"]),
            "device_fp": current_user.device_fp,
        },
    }


@app.post("/api/citizen/login")
async def citizen_login_or_enroll(request: Request, payload: CitizenLoginRequest):
    """Citizen sign-in (via username OR mobile number) / auto-enroll with persistent unique User ID."""
    client_ip = request.client.host if request.client else None
    captcha_ok = await _verify_turnstile_token(payload.cf_turnstile_token.strip(), client_ip)
    if not captcha_ok:
        raise HTTPException(status_code=400, detail="Cloudflare Turnstile verification failed.")

    ident = payload.username.strip()
    req_mode = (payload.mode or "auto").strip().lower()
    now = _now_iso()
    existing = get_citizen_by_identifier(ident)

    if req_mode == "login" and not existing:
        raise HTTPException(
            status_code=404,
            detail="Account not found with that username or mobile number. Please click Register New Account.",
        )
    if req_mode == "register" and existing:
        raise HTTPException(
            status_code=409,
            detail="An account already exists with this username or mobile number. Please use Sign In.",
        )

    geo_addr = ""
    resolved_district = payload.district.strip() or (existing["district"] if existing else "Amalapuram (Konaseema)")
    if payload.lat is not None and payload.lng is not None:
        g = await asyncio.to_thread(reverse_geocode, payload.lat, payload.lng)
        geo_addr = g["address"]
        if g["district"] and g["district"] != "Unknown":
            resolved_district = g["district"]

    if existing:
        if not await asyncio.to_thread(verify_password, payload.password, existing["password_hash"]):
            raise HTTPException(status_code=401, detail="Incorrect password / PIN for this account.")
        uid_val = existing.get("user_uid") or f"CK-USR-{uuid.uuid4().hex[:8].upper()}"
        keep_district = resolved_district if (payload.lat is not None or req_mode != "login") else existing["district"]
        with db_session() as conn:
            conn.execute(
                """
                UPDATE citizens
                SET user_uid = ?,
                    name = COALESCE(NULLIF(?, ''), name),
                    phone = COALESCE(NULLIF(?, ''), phone),
                    district = ?,
                    lat = COALESCE(?, lat),
                    lng = COALESCE(?, lng),
                    last_address = COALESCE(NULLIF(?, ''), last_address),
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    uid_val,
                    payload.name.strip(),
                    payload.phone.strip(),
                    keep_district,
                    payload.lat,
                    payload.lng,
                    geo_addr,
                    now,
                    existing["id"],
                ),
            )
            cit = conn.execute("SELECT * FROM citizens WHERE id = ?", (existing["id"],)).fetchone()
    else:
        uname = ident.lower()
        phone_val = payload.phone.strip()
        digits = "".join(ch for ch in ident if ch.isdigit())
        if len(digits) >= 10 and not phone_val:
            phone_val = digits[-10:]
        cname = payload.name.strip() or ident
        if req_mode == "register" and (len(cname) < 2 or not phone_val):
            raise HTTPException(status_code=400, detail="Full Name, Mobile Number, District and PIN are required to register.")
        new_uid = f"CK-USR-{uuid.uuid4().hex[:8].upper()}"
        with db_session() as conn:
            cur = conn.execute(
                """
                INSERT INTO citizens (
                    user_uid, username, password_hash, name, phone, district, lat, lng, last_address,
                    points, accepted_reports, total_reports, rejected_reports, reputation_score,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 100, ?, ?)
                """,
                (
                    new_uid,
                    uname,
                    await asyncio.to_thread(hash_password, payload.password),
                    cname,
                    phone_val,
                    resolved_district,
                    payload.lat,
                    payload.lng,
                    geo_addr or f"{resolved_district}, Andhra Pradesh",
                    now,
                    now,
                ),
            )
            cit = conn.execute("SELECT * FROM citizens WHERE id = ?", (cur.lastrowid,)).fetchone()

    token = create_access_token(
        {"sub": cit["username"], "uid": cit["id"], "user_uid": cit["user_uid"], "role": "CITIZEN", "district": cit["district"]}
    )
    fp = build_reporter_fp(request, request.headers.get("X-Device-FP"))
    tier_status = get_reporter_status(fp, citizen_username=cit["username"])
    return {
        "access_token": token,
        "token_type": "bearer",
        "citizen": {
            "id": cit["id"],
            "user_uid": cit["user_uid"],
            "username": cit["username"],
            "name": cit["name"],
            "phone": cit["phone"],
            "district": cit["district"],
            "lat": cit["lat"],
            "lng": cit["lng"],
            "last_address": cit["last_address"],
            "role": "CITIZEN",
            **tier_status,
        },
    }


@app.post("/api/citizen/forgot-password")
async def citizen_forgot_password(request: Request, payload: CitizenForgotPasswordRequest):
    """Reset citizen password using either their Username OR registered Mobile Number."""
    client_ip = request.client.host if request.client else None
    captcha_ok = await _verify_turnstile_token(payload.cf_turnstile_token.strip(), client_ip)
    if not captcha_ok:
        raise HTTPException(status_code=400, detail="Cloudflare Turnstile verification failed.")

    cit = get_citizen_by_identifier(payload.identifier)
    if not cit:
        raise HTTPException(
            status_code=404,
            detail="No citizen account matched that username or mobile number.",
        )

    new_hash = await asyncio.to_thread(hash_password, payload.new_password)
    now = _now_iso()
    with db_session() as conn:
        conn.execute(
            "UPDATE citizens SET password_hash = ?, updated_at = ? WHERE id = ?",
            (new_hash, now, cit["id"]),
        )
    return {
        "status": "ok",
        "username": cit["username"],
        "name": cit["name"],
        "user_uid": cit.get("user_uid", ""),
        "message": f"Password updated for {cit['name']} ({cit['username']}). You can now sign in.",
    }


@app.get("/api/citizen/me")
async def citizen_me(request: Request, current_citizen: Annotated[AuthCitizen, Depends(get_current_citizen)]):
    fp = build_reporter_fp(request, request.headers.get("X-Device-FP"))
    tier_status = get_reporter_status(fp, citizen_username=current_citizen.username)
    with db_session() as conn:
        recent_rows = conn.execute(
            """
            SELECT id, plate, violation, district, status, confidence, authenticity, annotated_path, media_path, created_at
            FROM reports
            WHERE citizen_username = ? AND confirmed = 1
            ORDER BY created_at DESC LIMIT 25
            """,
            (current_citizen.username,),
        ).fetchall()
        status_counts = conn.execute(
            """
            SELECT status, COUNT(*) as cnt FROM reports
            WHERE citizen_username = ? AND confirmed = 1
            GROUP BY status
            """,
            (current_citizen.username,),
        ).fetchall()
    return {
        "citizen": {
            **current_citizen.model_dump(),
            **tier_status,
        },
        "recent_reports": [dict(r) for r in recent_rows],
        "status_counts": {r["status"]: r["cnt"] for r in status_counts},
    }


@app.patch("/api/citizen/location")
async def update_citizen_location(
    payload: CitizenLocationRequest,
    current_citizen: Annotated[AuthCitizen, Depends(get_current_citizen)],
):
    geo = await asyncio.to_thread(reverse_geocode, payload.lat, payload.lng)
    dist = geo["district"] if geo["district"] != "Unknown" else current_citizen.district
    with db_session() as conn:
        conn.execute(
            "UPDATE citizens SET lat = ?, lng = ?, last_address = ?, district = ?, updated_at = ? WHERE id = ?",
            (round(payload.lat, 6), round(payload.lng, 6), geo["address"], dist, _now_iso(), current_citizen.id),
        )
    return {"lat": round(payload.lat, 6), "lng": round(payload.lng, 6), "address": geo["address"], "district": dist}


@app.get("/api/auth/me")
async def auth_me(current_user: Annotated[AuthUser, Depends(get_current_user)]):
    return current_user


@app.websocket("/ws/live-detect")
async def ws_live_detect(websocket: WebSocket):
    """Real-time Gemini-Live-style camera frame analysis via WebSocket (non-blocking worker thread)."""
    await websocket.accept()
    try:
        while True:
            frame_bytes = await websocket.receive_bytes()
            result = await asyncio.to_thread(analyze_live_frame, frame_bytes)
            await websocket.send_json(result)
    except WebSocketDisconnect:
        return
    except Exception:
        try:
            await websocket.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Officer Dashboard & Adjudication Routes (Location-Scoped)
# ---------------------------------------------------------------------------


@app.get("/api/reports")
async def list_reports(
    current_user: Annotated[AuthUser, Depends(get_current_user)],
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=50),
    status_filter: str = Query("ALL"),
    search: str = Query(""),
    all_locations: bool = Query(False),
):
    """List prioritized confirmed reports, strictly scoped by officer district unless Supervisor toggles all."""
    allow_all = current_user.role == "SUPERVISOR" and all_locations

    clauses = ["confirmed = 1"]
    params: list[Any] = []
    if not allow_all:
        clauses.append("LOWER(district) = LOWER(?)")
        params.append(current_user.district)

    if status_filter and status_filter != "ALL":
        clauses.append("status = ?")
        params.append(status_filter)

    if search.strip():
        q = f"%{search.strip()}%"
        clauses.append("(plate LIKE ? OR id LIKE ? OR violation LIKE ? OR address LIKE ?)")
        params.extend([q, q, q, q])

    where_sql = " AND ".join(clauses)
    offset = (page - 1) * page_size

    with db_session() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM reports WHERE {where_sql}", params).fetchone()[0]
        rows = conn.execute(
            f"""
            SELECT * FROM reports
            WHERE {where_sql}
            ORDER BY
                CASE status
                    WHEN 'Fast-track' THEN 1
                    WHEN 'Verify' THEN 2
                    WHEN 'Review' THEN 3
                    WHEN 'APPROVED' THEN 4
                    WHEN 'REJECTED' THEN 5
                    ELSE 6
                END,
                created_at DESC
            LIMIT ? OFFSET ?
            """,
            params + [page_size, offset],
        ).fetchall()

        # Stats scoped to the active view
        stat_clause = "confirmed = 1" if allow_all else "confirmed = 1 AND LOWER(district) = LOWER(?)"
        stat_params = [] if allow_all else [current_user.district]
        stat_rows = conn.execute(
            f"SELECT status, COUNT(*) as cnt FROM reports WHERE {stat_clause} GROUP BY status",
            stat_params,
        ).fetchall()
        defence_clause = "d.status = 'OPEN'" if allow_all else "d.status = 'OPEN' AND LOWER(c.district) = LOWER(?)"
        open_defences = conn.execute(
            f"""
            SELECT COUNT(*) FROM defence_cases d
            JOIN challans c ON c.id = d.challan_id
            WHERE {defence_clause}
            """,
            stat_params,
        ).fetchone()[0]

    counts = {r["status"]: r["cnt"] for r in stat_rows}
    return {
        "items": [_serialize_report_row(r) for r in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "scope_district": "All Locations" if allow_all else current_user.district,
        "all_locations_active": allow_all,
        "stats": {
            "total": sum(counts.values()),
            "fast_track": counts.get("Fast-track", 0),
            "review": counts.get("Review", 0),
            "verify": counts.get("Verify", 0),
            "approved": counts.get("APPROVED", 0),
            "rejected": counts.get("REJECTED", 0),
            "open_defences": open_defences,
        },
    }


@app.get("/api/reports/{report_id}")
async def get_report_detail(
    report_id: str,
    current_user: Annotated[AuthUser, Depends(get_current_user)],
    all_locations: bool = Query(False),
):
    with db_session() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Report not found")
        ensure_district_access(current_user, row["district"], allow_all_locations=all_locations)
        challan = conn.execute("SELECT * FROM challans WHERE report_id = ?", (report_id,)).fetchone()
        rep_row = conn.execute("SELECT score, total_reports, rejected_reports FROM reporters WHERE fp = ?", (row["reporter_fp"],)).fetchone()
        audits = conn.execute(
            "SELECT * FROM audit_log WHERE target_id = ? ORDER BY id DESC LIMIT 20",
            (report_id,),
        ).fetchall()

    return {
        "report": _serialize_report_row(row),
        "challan": dict(challan) if challan else None,
        "reporter": dict(rep_row) if rep_row else {"score": 100, "total_reports": 1, "rejected_reports": 0},
        "audit_log": [dict(a) for a in audits],
    }


@app.post("/api/reports/{report_id}/approve")
async def approve_report_and_issue_challan(
    report_id: str,
    payload: ApproveRequest,
    current_user: Annotated[AuthUser, Depends(get_current_user)],
):
    with db_session() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Report not found")
        ensure_district_access(current_user, row["district"], allow_all_locations=payload.all_locations)

        existing = conn.execute("SELECT * FROM challans WHERE report_id = ?", (report_id,)).fetchone()
        if existing:
            return {"challan_id": existing["id"], "challan": dict(existing)}

        plate = (payload.plate_override or row["plate"] or "UNKNOWN").strip().upper()
        challan_id = f"AP-CHK-{datetime.now(IST).strftime('%Y')}-{uuid.uuid4().hex[:5].upper()}"
        hide_name = 1 if current_user.hide_name_in_challan else 0
        display_officer_name = (
            "Traffic Inspector (Identity Protected)" if hide_name else current_user.name
        )
        text_en, text_te, text_hi = await asyncio.to_thread(
            draft_challan_texts,
            challan_id=challan_id,
            plate=plate,
            violation=row["violation"],
            fine_section=row["fine_section"] or "MV Act",
            fine_amount_inr=int(row["fine_amount_inr"] or 1000),
            district=row["district"],
            address=row["address"] or row["district"],
            incident_datetime=row["incident_datetime"] or _now_iso(),
            officer_name=display_officer_name,
            officer_badge=current_user.badge_id,
        )
        now = _now_iso()
        conn.execute(
            "UPDATE reports SET plate = ?, status = 'APPROVED', updated_at = ? WHERE id = ?",
            (plate, now, report_id),
        )
        conn.execute(
            """
            INSERT INTO challans (
                id, report_id, plate, officer_id, officer_name, officer_badge, hide_officer_name, device_fp,
                district, violation, fine_section, fine_amount_inr, text_en, text_te, text_hi,
                status, issued_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'ISSUED', ?, ?)
            """,
            (
                challan_id,
                report_id,
                plate,
                current_user.id,
                display_officer_name,
                current_user.badge_id,
                hide_name,
                current_user.device_fp,
                row["district"],
                row["violation"],
                row["fine_section"] or "MV Act",
                int(row["fine_amount_inr"] or 1000),
                text_en,
                text_te,
                text_hi,
                now,
                now,
            ),
        )
        cit_username = row["citizen_username"] if "citizen_username" in row.keys() else ""
        log_audit(
            conn,
            actor_id=current_user.id,
            actor_name=current_user.name,
            actor_role=current_user.role,
            device_fp=current_user.device_fp,
            action="APPROVE_REPORT",
            target_type="report",
            target_id=report_id,
            details={"challan_id": challan_id, "plate": plate},
            created_at=now,
        )
        log_audit(
            conn,
            actor_id=current_user.id,
            actor_name=display_officer_name,
            actor_role=current_user.role,
            device_fp=current_user.device_fp,
            action="ISSUE_CHALLAN",
            target_type="challan",
            target_id=challan_id,
            details={"report_id": report_id, "status": "ISSUED", "device_fp": current_user.device_fp},
            created_at=now,
        )
        challan = conn.execute("SELECT * FROM challans WHERE id = ?", (challan_id,)).fetchone()
    reward_info = award_accepted_point(cit_username) if cit_username else None
    return {"challan_id": challan_id, "challan": dict(challan), "citizen_reward": reward_info}


@app.post("/api/reports/{report_id}/reject")
async def reject_report(
    report_id: str,
    payload: RejectRequest,
    current_user: Annotated[AuthUser, Depends(get_current_user)],
):
    reason = payload.reason.strip().lower()
    if reason not in VALID_REJECT_REASONS:
        raise HTTPException(
            status_code=400,
            detail=f"Mandatory reason code must be one of: {', '.join(sorted(VALID_REJECT_REASONS))}",
        )

    with db_session() as conn:
        row = conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Report not found")
        ensure_district_access(current_user, row["district"], allow_all_locations=payload.all_locations)

        now = _now_iso()
        conn.execute(
            "UPDATE reports SET status = 'REJECTED', reject_reason = ?, updated_at = ? WHERE id = ?",
            (reason, now, report_id),
        )
        reporter_fp = row["reporter_fp"]
        cit_username = row["citizen_username"] if "citizen_username" in row.keys() else ""
        log_audit(
            conn,
            actor_id=current_user.id,
            actor_name=current_user.name,
            actor_role=current_user.role,
            device_fp=current_user.device_fp,
            action="REJECT_REPORT",
            target_type="report",
            target_id=report_id,
            details={"reason": reason},
            created_at=now,
        )

    new_score = apply_rejection_penalty(reporter_fp, penalty=10, citizen_username=cit_username or None)
    return {"status": "REJECTED", "reason": reason, "reporter_new_score": new_score}


# ---------------------------------------------------------------------------
# Public Citizen Portal & Defence Re-Review Routes
# ---------------------------------------------------------------------------


def _sanitize_public_challan(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("hide_officer_name"):
        row["officer_name"] = "Traffic Inspector (Identity Protected)"
        row["inspector_visible"] = False
    else:
        row["inspector_visible"] = True
    return row


@app.get("/api/public/challans")
async def lookup_challans_by_plate(plate: str = Query(..., min_length=3)):
    normalized = re.sub(r"[^A-Z0-9]", "", plate.upper())
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT c.*, r.media_path, r.annotated_path, r.lat, r.lng, r.address, r.incident_datetime
            FROM challans c
            JOIN reports r ON r.id = c.report_id
            WHERE REPLACE(UPPER(c.plate), ' ', '') LIKE ?
            ORDER BY c.issued_at DESC
            """,
            (f"%{normalized}%",),
        ).fetchall()
    return {"plate": normalized, "challans": [_sanitize_public_challan(dict(r)) for r in rows]}


@app.get("/api/public/challans/{challan_id}")
async def get_public_challan_detail(challan_id: str):
    with db_session() as conn:
        row = conn.execute(
            """
            SELECT c.*, r.media_path, r.annotated_path, r.audio_path, r.lat, r.lng, r.address,
                   r.incident_datetime, r.vehicle_type, r.vehicle_color, r.description,
                   r.authenticity, r.confidence, r.location_confidence
            FROM challans c
            JOIN reports r ON r.id = c.report_id
            WHERE c.id = ?
            """,
            (challan_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Challan not found")

        defences = conn.execute(
            "SELECT * FROM defence_cases WHERE challan_id = ? ORDER BY created_at DESC",
            (challan_id,),
        ).fetchall()
        history = conn.execute(
            """
            SELECT action, actor_name, actor_role, device_fp, details_json, created_at
            FROM audit_log
            WHERE target_type = 'challan' AND target_id = ?
            ORDER BY id ASC
            """,
            (challan_id,),
        ).fetchall()

    challan_dict = _sanitize_public_challan(dict(row))
    sanitized_history = []
    for h in history:
        hd = dict(h)
        if challan_dict.get("hide_officer_name") and hd.get("actor_role") in ("OFFICER", "SUPERVISOR"):
            hd["actor_name"] = "Traffic Inspector (Identity Protected)"
        sanitized_history.append({**hd, "details": json.loads(hd["details_json"] or "{}")})

    return {
        "challan": challan_dict,
        "defence_cases": [dict(d) for d in defences],
        "status_history": sanitized_history,
    }


@app.post("/api/challans/{challan_id}/defence")
async def submit_citizen_defence(
    challan_id: str,
    reason: str = Form(..., min_length=5),
    evidence: UploadFile | None = File(None),
):
    with db_session() as conn:
        challan = conn.execute("SELECT * FROM challans WHERE id = ?", (challan_id,)).fetchone()
        if not challan:
            raise HTTPException(status_code=404, detail="Challan not found")

        evidence_url = ""
        defence_id = f"DEF-{datetime.now(IST).strftime('%Y%m%d')}-{uuid.uuid4().hex[:5].upper()}"
        if evidence and evidence.filename:
            ext = Path(evidence.filename).suffix.lower() or ".jpg"
            fname = f"{defence_id}{ext}"
            abs_p = UPLOADS_DIR / "defence" / fname
            data = await evidence.read()
            if data:
                abs_p.write_bytes(data)
                evidence_url = f"/uploads/defence/{fname}"

        now = _now_iso()
        conn.execute(
            """
            INSERT INTO defence_cases (id, challan_id, reason, evidence_path, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, 'OPEN', ?, ?)
            """,
            (defence_id, challan_id, reason.strip(), evidence_url, now, now),
        )
        conn.execute(
            "UPDATE challans SET status = 'UNDER REVIEW', updated_at = ? WHERE id = ?",
            (now, challan_id),
        )
        log_audit(
            conn,
            actor_id=None,
            actor_name=f"Citizen ({challan['plate']})",
            actor_role="CITIZEN",
            device_fp="citizen-portal",
            action="CITIZEN_DEFENCE",
            target_type="challan",
            target_id=challan_id,
            details={"defence_id": defence_id, "status": "UNDER REVIEW", "reason": reason.strip()[:120]},
            created_at=now,
        )

    return {"defence_id": defence_id, "challan_id": challan_id, "status": "UNDER REVIEW"}


@app.get("/api/defence/queue")
async def list_defence_cases(
    current_user: Annotated[AuthUser, Depends(get_current_user)],
    all_locations: bool = Query(False),
):
    allow_all = current_user.role == "SUPERVISOR" and all_locations
    where_sql = "1=1" if allow_all else "LOWER(c.district) = LOWER(?)"
    params = [] if allow_all else [current_user.district]

    with db_session() as conn:
        rows = conn.execute(
            f"""
            SELECT d.*, c.plate, c.district, c.violation, c.fine_amount_inr, c.status AS challan_status,
                   c.report_id, r.annotated_path, r.media_path
            FROM defence_cases d
            JOIN challans c ON c.id = d.challan_id
            JOIN reports r ON r.id = c.report_id
            WHERE {where_sql}
            ORDER BY CASE d.status WHEN 'OPEN' THEN 1 ELSE 2 END, d.created_at DESC
            """,
            params,
        ).fetchall()
    return {"items": [dict(r) for r in rows]}


@app.post("/api/defence/{defence_id}/resolve")
async def resolve_defence_case(
    defence_id: str,
    payload: DefenceResolveRequest,
    current_user: Annotated[AuthUser, Depends(get_current_user)],
):
    decision = payload.decision.upper().strip()
    if decision not in ("CONFIRMED", "REVOKED"):
        raise HTTPException(status_code=400, detail="Decision must be CONFIRMED or REVOKED")

    with db_session() as conn:
        row = conn.execute(
            """
            SELECT d.*, c.district, c.id AS cid
            FROM defence_cases d
            JOIN challans c ON c.id = d.challan_id
            WHERE d.id = ?
            """,
            (defence_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Defence case not found")
        ensure_district_access(current_user, row["district"], allow_all_locations=payload.all_locations)

        now = _now_iso()
        d_status = "CONFIRMED_CHALLAN" if decision == "CONFIRMED" else "REVOKED_CHALLAN"
        conn.execute(
            """
            UPDATE defence_cases
            SET status = ?, officer_notes = ?, reviewed_by = ?, updated_at = ?
            WHERE id = ?
            """,
            (d_status, payload.notes.strip(), current_user.id, now, defence_id),
        )
        conn.execute(
            "UPDATE challans SET status = ?, updated_at = ? WHERE id = ?",
            (decision, now, row["cid"]),
        )
        log_audit(
            conn,
            actor_id=current_user.id,
            actor_name=current_user.name,
            actor_role=current_user.role,
            device_fp=current_user.device_fp,
            action=f"{decision}_CHALLAN",
            target_type="challan",
            target_id=row["cid"],
            details={"defence_id": defence_id, "status": decision, "notes": payload.notes.strip()},
            created_at=now,
        )
    return {"defence_id": defence_id, "challan_id": row["cid"], "challan_status": decision}
