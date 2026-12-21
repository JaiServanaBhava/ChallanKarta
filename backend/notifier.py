"""AI Accident Classifier + Async SMTP Email, SMS & AI Voice Call Notifier for ChallanKarta SOS.

Security & safety design:
  - SMTP/Twilio credentials come from env vars first, falling back to config/notifications.json.
  - Public emergency lines (112/108/101/1033) are NEVER auto-dialed by an unauthorized bot;
    instead the API returns direct one-tap dial numbers + an AI-generated English/Telugu voice
    briefing script (playable via browser speechSynthesis or sent via Twilio TwiML <Say> ONLY
    to your configured SOS_ALERT_PHONE / demo control-room number).
  - Every channel honestly reports its real status: SENT / QUEUED / NOT_CONFIGURED / ERROR.
"""

from __future__ import annotations

import email.utils
import mimetypes
import os
import re
import smtplib
from email.message import EmailMessage
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import cv2
import httpx
import numpy as np

from .database import load_config_json


def _load_notif_config() -> dict[str, Any]:
    try:
        cfg = load_config_json("notifications.json")
    except Exception:
        cfg = {}
    smtp_cfg = dict(cfg.get("smtp") or {})
    tw_cfg = dict(cfg.get("twilio") or {})

    # Environment variables always override JSON config
    host = os.getenv("SMTP_HOST", "").strip() or str(smtp_cfg.get("host") or "").strip()
    port_raw = os.getenv("SMTP_PORT", "").strip() or str(smtp_cfg.get("port") or 587)
    try:
        port = int(port_raw)
    except Exception:
        port = 587
    user = os.getenv("SMTP_USER", "").strip() or str(smtp_cfg.get("username") or "").strip()
    password = os.getenv("SMTP_PASS", "").strip() or str(smtp_cfg.get("password") or "").strip()
    from_email = os.getenv("SMTP_FROM", "").strip() or str(smtp_cfg.get("from_email") or "").strip() or user

    env_recips = os.getenv("SOS_ALERT_EMAILS", "").strip()
    if env_recips:
        recipients = [r.strip() for r in env_recips.split(",") if r.strip()]
    else:
        recipients = [str(r).strip() for r in (smtp_cfg.get("sos_recipients") or []) if str(r).strip()]

    use_ssl = os.getenv("SMTP_USE_SSL", "").lower() in ("1", "true", "yes") or bool(smtp_cfg.get("use_ssl")) or port == 465
    use_tls = (not use_ssl) and (os.getenv("SMTP_USE_TLS", "1").lower() in ("1", "true", "yes") or bool(smtp_cfg.get("use_tls", True)))

    tw_sid = os.getenv("TWILIO_ACCOUNT_SID", "").strip() or str(tw_cfg.get("account_sid") or "").strip()
    tw_tok = os.getenv("TWILIO_AUTH_TOKEN", "").strip() or str(tw_cfg.get("auth_token") or "").strip()
    tw_from = os.getenv("TWILIO_FROM_NUMBER", "").strip() or str(tw_cfg.get("from_number") or "").strip()
    tw_to = os.getenv("SOS_ALERT_PHONE", "").strip() or str(tw_cfg.get("sos_alert_phone") or "").strip()

    return {
        "smtp": {
            "host": host,
            "port": port,
            "username": user,
            "password": password,
            "from_email": from_email,
            "recipients": recipients,
            "use_ssl": use_ssl,
            "use_tls": use_tls,
            "configured": bool(host and from_email and recipients),
        },
        "twilio": {
            "account_sid": tw_sid,
            "auth_token": tw_tok,
            "from_number": tw_from,
            "to_phone": tw_to,
            "configured": bool(tw_sid and tw_tok and tw_from and tw_to),
        },
    }


def get_notification_status() -> dict[str, Any]:
    """Return non-secret configuration readiness for /api/server/info."""
    cfg = _load_notif_config()
    return {
        "smtp_configured": cfg["smtp"]["configured"],
        "smtp_host": cfg["smtp"]["host"] or "",
        "smtp_recipient_count": len(cfg["smtp"]["recipients"]),
        "twilio_configured": cfg["twilio"]["configured"],
    }


def _detect_fire_smoke_ratio(img_bgr: np.ndarray) -> tuple[float, bool]:
    """Fast HSV flame/smoke signature detector for road-fire SOS frames."""
    try:
        small = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        flame = (
            ((hsv[:, :, 0] <= 24) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 150)
            & (hsv[:, :, 2] >= 200)
        )
        ratio = float(np.mean(flame))
        return round(ratio, 4), bool(ratio >= 0.035)
    except Exception:
        return 0.0, False


def _extract_sos_frame(media_path: Path | None, media_type: str) -> np.ndarray | None:
    if not media_path or not media_path.exists():
        return None
    try:
        if media_type == "video":
            cap = cv2.VideoCapture(str(media_path))
            ok, frame = cap.read()
            cap.release()
            return frame if ok else None
        return cv2.imread(str(media_path))
    except Exception:
        return None


def classify_sos_accident(
    *,
    sos_type: str,
    description: str,
    address: str,
    district: str,
    lat: float,
    lng: float,
    reporter_phone: str,
    media_path: Path | None = None,
    media_type: str = "none",
    plate_hint: str = "",
) -> dict[str, Any]:
    """Multi-frame AI Incident / Hit-and-Run / Fire / Disaster Classifier + Dual Violation Extractor."""
    try:
        from .incident_detector import analyze_incident_media

        res = analyze_incident_media(
            media_path=media_path if (media_path and media_path.exists()) else None,
            sos_type=sos_type,
            description=description,
            plate_hint=plate_hint,
            address=address,
            district=district,
            lat=lat,
            lng=lng,
            reporter_phone=reporter_phone,
        )
        # Always treat direct /api/sos submissions as emergency even if no visual trigger fired
        if not res.get("is_emergency_incident"):
            res["incident_type"] = sos_type.strip() or "Road Emergency"
            res["accident_type"] = res["incident_type"]
            res["severity"] = "HIGH"
            res["summary"] = (
                f"AI Triaged: {res['incident_type']} (HIGH)"
                + (
                    f" • {res.get('vehicles_detected', 0)} vehicle(s), {res.get('persons_detected', 0)} person(s)"
                    if (res.get("vehicles_detected") or res.get("persons_detected"))
                    else ""
                )
            )
        return res
    except Exception:
        pass

    loc_short = address or f"{district}, Andhra Pradesh"
    return {
        "is_emergency_incident": True,
        "auto_route_to_sos": True,
        "accident_type": sos_type.strip() or "Road Emergency",
        "incident_type": sos_type.strip() or "Road Emergency",
        "severity": "HIGH",
        "vehicles_detected": 0,
        "persons_detected": 0,
        "fire_detected": False,
        "fire_ratio": 0.0,
        "detected_violations": [],
        "violation_also_detected": False,
        "tools_used": [],
        "evidence_signals": [],
        "recommended_services": [
            {"label": "Emergency 112", "phone": "112"},
            {"label": "Ambulance 108", "phone": "108"},
            {"label": "NHAI Toll Aid 1033", "phone": "1033"},
        ],
        "primary_dial_number": "112",
        "voice_script_en": f"Emergency alert. {sos_type} at {loc_short}. GPS {lat:.4f} north, {lng:.4f} east. Caller {reporter_phone or 'anonymous'}. Please send immediate assistance.",
        "voice_script_te": f"అత్యవసర హెచ్చరిక. {sos_type}. స్థలం: {loc_short}. దయచేసి వెంటనే సహాయం పంపండి.",
        "summary": f"AI Triaged: {sos_type or 'Road Emergency'} (HIGH)",
    }


def send_sos_email(payload: dict[str, Any], media_abs: Path | None = None) -> dict[str, Any]:
    """Send real SMTP email with GPS map link, AI accident classification, nearest toll/pump & proof attachment."""
    smtp_cfg = _load_notif_config()["smtp"]
    if not smtp_cfg["configured"]:
        return {
            "channel": "email",
            "status": "NOT_CONFIGURED",
            "detail": "Set SMTP_HOST, SMTP_FROM, SMTP_USER, SMTP_PASS, and SOS_ALERT_EMAILS (or config/notifications.json).",
        }

    ai_info = payload.get("ai_analysis") or {}
    lat, lng = float(payload.get("lat", 0.0)), float(payload.get("lng", 0.0))
    map_url = f"https://www.openstreetmap.org/?mlat={lat}&mlon={lng}#map=16/{lat}/{lng}"
    toll = payload.get("nearest_toll") or {}
    pump = payload.get("nearest_pump") or {}
    viols = payload.get("detected_violations") or ai_info.get("detected_violations") or []
    viol_text = "; ".join(f"{v.get('name')} ({v.get('fine_section', '')})" for v in viols) if viols else "None"
    linked_rpt = payload.get("linked_report_id") or ""
    plate_hint = payload.get("plate") or ""

    msg = EmailMessage()
    msg["Subject"] = f"[SOS {ai_info.get('severity', 'HIGH')}] {ai_info.get('accident_type', payload.get('sos_type', 'Accident'))} — {payload.get('district', 'AP')} ({payload.get('sos_id')})"
    msg["From"] = smtp_cfg["from_email"]
    msg["To"] = ", ".join(smtp_cfg["recipients"])
    msg["Date"] = email.utils.formatdate(localtime=True)

    plain_body = (
        f"CHALLANKARTA EMERGENCY SOS ALERT\n"
        f"SOS ID: {payload.get('sos_id')}\n"
        f"AI Type: {ai_info.get('accident_type', payload.get('sos_type'))} | Severity: {ai_info.get('severity', 'HIGH')}\n"
        f"Summary: {ai_info.get('summary', '')}\n"
        + (f"Linked Violation Report: {linked_rpt}\n" if linked_rpt else "")
        + (f"Suspect Vehicle Plate: {plate_hint}\n" if plate_hint else "")
        + f"Detected Traffic Violation(s): {viol_text}\n"
        f"Reporter: {payload.get('reporter_name')} | Phone: {payload.get('reporter_phone')}\n"
        f"Location: {payload.get('address')} ({payload.get('district')})\n"
        f"Map: {map_url}\n"
        f"Description: {payload.get('description')}\n"
        f"Nearest Station: {payload.get('dispatched_station')} ({payload.get('distance_km')} km)\n"
        f"Nearest Toll Plaza (1033 Fuel/Crane Aid): {toll.get('name', 'Call 1033')} ({toll.get('distance_km', '?')} km)\n"
        f"Nearest Petrol Pump: {pump.get('name', 'Call 1800-2333-555')} ({pump.get('distance_km', '?')} km)\n"
        f"\nVoice Dispatch Script:\n{ai_info.get('voice_script_en', '')}\n"
    )
    msg.set_content(plain_body)

    viol_html = (
        f"<p style='margin:6px 0;color:#fca5a5;'><strong>Also Detected Violation(s):</strong> {xml_escape(viol_text)}</p>"
        if viols else ""
    )
    plate_html = (
        f"<p style='margin:4px 0;'><strong>Vehicle Plate:</strong> <code style='background:#1e293b;padding:2px 6px;border-radius:4px;'>{xml_escape(plate_hint)}</code></p>"
        if plate_hint else ""
    )
    html_body = f"""
    <div style="font-family:Segoe UI,Arial,sans-serif;max-width:640px;margin:auto;background:#0f172a;color:#f8fafc;padding:20px;border-radius:12px;border:2px solid #fb7185;">
      <h2 style="margin:0 0 8px;color:#fda4af;">🚨 ChallanKarta SOS Alert — {xml_escape(str(ai_info.get('severity', 'HIGH')))}</h2>
      <p style="margin:4px 0;"><strong>ID:</strong> {xml_escape(str(payload.get('sos_id')))} &nbsp;|&nbsp; <strong>Type:</strong> {xml_escape(str(ai_info.get('accident_type', payload.get('sos_type'))))}</p>
      {plate_html}
      {viol_html}
      <p style="margin:4px 0;"><strong>Reporter:</strong> {xml_escape(str(payload.get('reporter_name')))} ({xml_escape(str(payload.get('reporter_phone')))})</p>
      <p style="margin:4px 0;"><strong>Location:</strong> {xml_escape(str(payload.get('address')))} ({xml_escape(str(payload.get('district')))})</p>
      <p style="margin:8px 0;"><a href="{map_url}" style="background:#10b981;color:#052e16;padding:8px 14px;border-radius:8px;text-decoration:none;font-weight:bold;">Open Live GPS Map</a></p>
      <p style="margin:8px 0;background:#1e293b;padding:10px;border-radius:8px;"><strong>Details:</strong> {xml_escape(str(payload.get('description')))}</p>
      <p style="margin:4px 0;color:#fde68a;"><strong>Nearest Toll Plaza (1033 Fuel/Rescue Aid):</strong> {xml_escape(str(toll.get('name', 'Call 1033')))} ({toll.get('distance_km', '?')} km)</p>
      <p style="margin:4px 0;color:#6ee7b7;"><strong>Nearest Petrol Pump:</strong> {xml_escape(str(pump.get('name', 'N/A')))} ({pump.get('distance_km', '?')} km)</p>
      <p style="margin:8px 0 0;font-size:12px;color:#cbd5e1;">AI Voice Briefing: {xml_escape(str(ai_info.get('voice_script_en', '')))}</p>
    </div>
    """
    msg.add_alternative(html_body, subtype="html")

    # Attach photo/video proof if reasonably sized (<= 8 MB)
    if media_abs and media_abs.exists():
        try:
            if media_abs.stat().st_size <= 8 * 1024 * 1024:
                ctype, _ = mimetypes.guess_type(str(media_abs))
                maintype, subtype = (ctype or "application/octet-stream").split("/", 1)
                msg.add_attachment(media_abs.read_bytes(), maintype=maintype, subtype=subtype, filename=media_abs.name)
        except Exception:
            pass

    try:
        if smtp_cfg["use_ssl"]:
            with smtplib.SMTP_SSL(smtp_cfg["host"], smtp_cfg["port"], timeout=10) as srv:
                if smtp_cfg["username"] and smtp_cfg["password"]:
                    srv.login(smtp_cfg["username"], smtp_cfg["password"])
                srv.send_message(msg)
        else:
            with smtplib.SMTP(smtp_cfg["host"], smtp_cfg["port"], timeout=10) as srv:
                srv.ehlo()
                if smtp_cfg["use_tls"]:
                    srv.starttls()
                    srv.ehlo()
                if smtp_cfg["username"] and smtp_cfg["password"]:
                    srv.login(smtp_cfg["username"], smtp_cfg["password"])
                srv.send_message(msg)
        return {"channel": "email", "status": "SENT", "recipients": len(smtp_cfg["recipients"])}
    except Exception as exc:
        return {"channel": "email", "status": "ERROR", "detail": str(exc)[:200]}


def send_sos_sms(payload: dict[str, Any]) -> dict[str, Any]:
    """Optional Twilio SMS dispatch to configured SOS_ALERT_PHONE."""
    tw = _load_notif_config()["twilio"]
    if not tw["configured"]:
        return {
            "channel": "sms",
            "status": "NOT_CONFIGURED",
            "detail": "Set TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, and SOS_ALERT_PHONE.",
        }
    ai_info = payload.get("ai_analysis") or {}
    lat, lng = float(payload.get("lat", 0.0)), float(payload.get("lng", 0.0))
    body = (
        f"SOS {ai_info.get('severity', 'HIGH')}: {ai_info.get('accident_type', payload.get('sos_type'))} "
        f"at {payload.get('district')} ({lat:.5f},{lng:.5f}). "
        f"Caller: {payload.get('reporter_phone')}. ID: {payload.get('sos_id')}"
    )[:1550]
    url = f"https://api.twilio.com/2010-04-01/Accounts/{tw['account_sid']}/Messages.json"
    try:
        with httpx.Client(timeout=8.0, auth=(tw["account_sid"], tw["auth_token"])) as client:
            r = client.post(url, data={"From": tw["from_number"], "To": tw["to_phone"], "Body": body})
            if 200 <= r.status_code < 300:
                return {"channel": "sms", "status": "SENT", "to": tw["to_phone"]}
            return {"channel": "sms", "status": "ERROR", "detail": f"HTTP {r.status_code}"}
    except Exception as exc:
        return {"channel": "sms", "status": "ERROR", "detail": str(exc)[:180]}


def place_ai_voice_call(payload: dict[str, Any]) -> dict[str, Any]:
    """Optional Twilio AI Voice Call (TwiML <Say>) ONLY to configured SOS_ALERT_PHONE (never bots 112!)."""
    tw = _load_notif_config()["twilio"]
    if not tw["configured"]:
        return {
            "channel": "voice_call",
            "status": "NOT_CONFIGURED",
            "detail": "Direct 112 dial + browser AI voice briefing available; configure Twilio for automated test/desk calls.",
        }
    # Safety guard: refuse automated bot calls directly to public emergency shortcodes
    target_digits = re.sub(r"\D", "", tw["to_phone"])
    if target_digits in ("100", "101", "108", "112", "1033", "911"):
        return {
            "channel": "voice_call",
            "status": "BLOCKED_SAFETY",
            "detail": "Automated AI calls cannot directly dial public emergency shortcodes; use the one-tap Call 112 button.",
        }
    ai_info = payload.get("ai_analysis") or {}
    script = xml_escape(str(ai_info.get("voice_script_en") or f"Emergency SOS alert at {payload.get('district')}."))
    twiml = f"<Response><Say voice='alice' language='en-IN'>{script}</Say><Pause length='1'/><Say voice='alice' language='en-IN'>Repeating. {script}</Say></Response>"
    url = f"https://api.twilio.com/2010-04-01/Accounts/{tw['account_sid']}/Calls.json"
    try:
        with httpx.Client(timeout=8.0, auth=(tw["account_sid"], tw["auth_token"])) as client:
            r = client.post(url, data={"From": tw["from_number"], "To": tw["to_phone"], "Twiml": twiml})
            if 200 <= r.status_code < 300:
                return {"channel": "voice_call", "status": "PLACED", "to": tw["to_phone"]}
            return {"channel": "voice_call", "status": "ERROR", "detail": f"HTTP {r.status_code}"}
    except Exception as exc:
        return {"channel": "voice_call", "status": "ERROR", "detail": str(exc)[:180]}


def dispatch_sos_notifications_bg(payload: dict[str, Any], media_abs: Path | None = None) -> dict[str, Any]:
    """Send configured SMTP email, SMS, and optional AI voice call in background."""
    email_res = send_sos_email(payload, media_abs=media_abs)
    sms_res = send_sos_sms(payload)
    call_res = place_ai_voice_call(payload)
    return {"email": email_res, "sms": sms_res, "voice_call": call_res}
