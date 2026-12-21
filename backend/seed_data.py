"""Database seeding for immediate demo of district scoping, review queue, and citizen lookup."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from PIL import Image, ImageDraw

from .ai_engine import draft_challan_texts
from .auth import hash_password
from .database import UPLOADS_DIR, db_session, init_db, log_audit

IST = timezone(timedelta(hours=5, minutes=30))
_SEED_LOCK = threading.Lock()


def _create_demo_evidence_images(report_id: str, plate: str, violation: str, district: str) -> tuple[str, str]:
    """Generate clean JPEG evidence and annotated bounding-box images for seeded reports."""
    media_rel = f"media/{report_id}.jpg"
    ann_rel = f"annotated/{report_id}.jpg"
    media_abs = UPLOADS_DIR / media_rel
    ann_abs = UPLOADS_DIR / ann_rel
    media_abs.parent.mkdir(parents=True, exist_ok=True)
    ann_abs.parent.mkdir(parents=True, exist_ok=True)

    if not media_abs.exists():
        img = Image.new("RGB", (800, 480), color=(30, 41, 59))
        draw = ImageDraw.Draw(img)
        # Asphalt road + lane divider
        draw.rectangle([0, 210, 800, 480], fill=(51, 65, 85))
        for x in range(20, 780, 90):
            draw.rectangle([x, 335, x + 48, 345], fill=(250, 204, 21))
        # Stylized vehicle silhouette + number plate
        draw.rounded_rectangle([260, 175, 540, 355], radius=18, fill=(15, 118, 110))
        draw.ellipse([285, 310, 365, 390], fill=(15, 23, 42))
        draw.ellipse([435, 310, 515, 390], fill=(15, 23, 42))
        draw.rectangle([340, 275, 460, 305], fill=(248, 250, 252), outline=(15, 23, 42), width=2)
        draw.text((352, 284), plate, fill=(15, 23, 42))
        draw.text((24, 22), f"AP Traffic Citizen Evidence | {district}", fill=(226, 232, 240))
        draw.text((24, 44), f"Plate: {plate}", fill=(148, 163, 184))
        img.save(media_abs, "JPEG", quality=88)

    if not ann_abs.exists():
        ann = Image.open(media_abs).copy()
        draw = ImageDraw.Draw(ann)
        draw.rectangle([250, 165, 550, 395], outline=(239, 68, 68), width=4)
        draw.rectangle([250, 138, 550, 165], fill=(239, 68, 68))
        draw.text((258, 145), f"{violation[:28]} | {plate}", fill=(255, 255, 255))
        ann.save(ann_abs, "JPEG", quality=88)

    return f"/uploads/{media_rel}", f"/uploads/{ann_rel}"


def seed_if_empty() -> None:
    """Populate users, 12 sample AP reports, sample challans, and a defence case if DB is empty."""
    with _SEED_LOCK:
        _seed_if_empty_unlocked()


def _seed_if_empty_unlocked() -> None:
    init_db()
    with db_session() as conn:
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if user_count > 0:
            return

        now = datetime.now(IST)
        now_iso = now.isoformat(timespec="seconds")

        pw_hash = hash_password("traffic123")
        cit_pw_hash = hash_password("citizen123")
        users = [
            ("CK-OFF-KNL001", "officer_kurnool", pw_hash, "SI K. Venkata Rao", "AP-KNL-412", "Kurnool", "venkat.knl@challankarta.local", "9848011223", "OFFICER", now_iso),
            ("CK-OFF-VJA002", "officer_vijayawada", pw_hash, "CI M. Lakshmi Narayana", "AP-VJA-208", "Vijayawada", "lakshmi.vja@challankarta.local", "9848022334", "OFFICER", now_iso),
            ("CK-OFF-SUP003", "supervisor_ap", pw_hash, "ACP R. Srinivasulu", "AP-HQ-009", "Kurnool", "srinivas.hq@challankarta.local", "9848000001", "SUPERVISOR", now_iso),
            # District desk accounts (same username = district name, same password = traffic123)
            ("CK-OFF-KNL101", "kurnool", pw_hash, "Reviewer (Kurnool Desk)", "CK-KNL-101", "Kurnool", "kurnool@challankarta.local", "9848010001", "OFFICER", now_iso),
            ("CK-OFF-VJA102", "vijayawada", pw_hash, "Reviewer (Vijayawada Desk)", "CK-VJA-102", "Vijayawada", "vijayawada@challankarta.local", "9848010002", "OFFICER", now_iso),
            ("CK-OFF-GNT103", "guntur", pw_hash, "Reviewer (Guntur Desk)", "CK-GNT-103", "Guntur", "guntur@challankarta.local", "9848010003", "OFFICER", now_iso),
            ("CK-OFF-VSP104", "visakhapatnam", pw_hash, "Reviewer (Vizag Desk)", "CK-VSP-104", "Visakhapatnam", "vizag@challankarta.local", "9848010004", "OFFICER", now_iso),
            ("CK-OFF-TPT105", "tirupati", pw_hash, "Reviewer (Tirupati Desk)", "CK-TPT-105", "Tirupati", "tirupati@challankarta.local", "9848010005", "OFFICER", now_iso),
            ("CK-OFF-ATP106", "anantapur", pw_hash, "Reviewer (Anantapur Desk)", "CK-ATP-106", "Anantapur", "anantapur@challankarta.local", "9848010006", "OFFICER", now_iso),
            ("CK-OFF-NLR107", "nellore", pw_hash, "Reviewer (Nellore Desk)", "CK-NLR-107", "Nellore", "nellore@challankarta.local", "9848010007", "OFFICER", now_iso),
            ("CK-OFF-KKD108", "kakinada", pw_hash, "Reviewer (Kakinada Desk)", "CK-KKD-108", "Kakinada", "kakinada@challankarta.local", "9848010008", "OFFICER", now_iso),
            ("CK-OFF-AMP109", "amalapuram", pw_hash, "Reviewer (Amalapuram Konaseema Desk)", "CK-AMP-109", "Amalapuram (Konaseema)", "amalapuram@challankarta.local", "9848010009", "OFFICER", now_iso),
        ]
        conn.executemany(
            """
            INSERT INTO users (user_uid, username, password_hash, name, badge_id, district, email, phone, role, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            users,
        )

        # Sample citizen accounts showing Bronze (14 accepted) & Silver (108 accepted -> 20/day) tiers
        conn.executemany(
            """
            INSERT INTO citizens (
                user_uid, username, password_hash, name, phone, district, lat, lng, last_address,
                points, accepted_reports, total_reports, rejected_reports, reputation_score, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                ("CK-USR-RAV101", "ravi_knl", cit_pw_hash, "Ravi Kumar", "9900112233", "Kurnool", 15.8281, 78.0373, "Konda Reddy Fort, Kurnool", 14, 14, 15, 0, 100, now_iso, now_iso),
                ("CK-USR-ANI102", "anitha_vja", cit_pw_hash, "Anitha Devi", "9900445566", "Vijayawada", 16.5062, 80.6480, "Benz Circle, Vijayawada", 108, 108, 112, 1, 90, now_iso, now_iso),
            ],
        )

        # 12 realistic reports across Kurnool (6) and Vijayawada (6)
        samples = [
            ("RPT-2026-1001", "AP21CD4582", "Riding Without Helmet", "helmetless_riding", "Protective Headgear Violation", "MV Act Sec. 129 / 194D (₹1,000)", 1000, 0.97, 92, 15.8289, 78.0378, "Kurnool", "Near Konda Reddy Fort, Kurnool, Andhra Pradesh", "Fast-track", "Two-Wheeler", "Black", 2, "No Helmet Detected", ""),
            ("RPT-2026-1002", "AP21AB9012", "Triple Riding on Two-Wheeler", "triple_riding", "Excess Pillion Passengers (3+)", "MV Act Sec. 128 / 194C (₹1,000)", 1000, 0.96, 88, 15.8225, 78.0462, "Kurnool", "Raj Vihar Circle, Kurnool, Andhra Pradesh", "Fast-track", "Motorcycle", "Red / Maroon", 3, "No Helmet Detected", ""),
            ("RPT-2026-1003", "AP21EF3341", "Wrong-Side Driving", "wrong_side_driving", "Driving Against Traffic Flow", "MV Act Sec. 184 (Dangerous Driving, ₹5,000)", 5000, 0.89, 81, 15.8331, 78.0410, "Kurnool", "Bellary Chowrasta, Kurnool, Andhra Pradesh", "Review", "Car", "White", 1, "N/A", ""),
            ("RPT-2026-1004", "AP21GH7710", "Wrong / No-Parking Violation", "wrong_parking", "Obstruction / Prohibited Zone Parking", "MV Act Sec. 122 / 177 (₹500 - ₹1,500)", 1000, 0.84, 61, 15.8298, 78.0355, "Kurnool", "Park Road No-Parking Zone, Kurnool, Andhra Pradesh", "Verify", "Car", "Silver / Grey", 0, "N/A", "parked in no parking zone"),
            ("RPT-2026-1005", "AP21JK1129", "Mobile Phone Use While Driving", "phone_use", "Distracted Driving / Handheld Device", "MV Act Sec. 184(c) (₹5,000)", 5000, 0.91, 86, 15.8199, 78.0491, "Kurnool", "GGH Hospital Road, Kurnool, Andhra Pradesh", "Review", "Motorcycle", "Blue", 1, "Helmet Presumed", ""),
            ("RPT-2026-1006", "AP21LM5520", "Riding Without Helmet", "helmetless_riding", "Protective Headgear Violation", "MV Act Sec. 129 / 194D (₹1,000)", 1000, 0.96, 94, 15.8255, 78.0402, "Kurnool", "C Camp Centre, Kurnool, Andhra Pradesh", "APPROVED", "Motorcycle", "Black", 1, "No Helmet Detected", ""),

            ("RPT-2026-1007", "AP16AB1234", "Triple Riding on Two-Wheeler", "triple_riding", "Excess Pillion Passengers (3+)", "MV Act Sec. 128 / 194C (₹1,000)", 1000, 0.97, 91, 16.5025, 80.6512, "Vijayawada", "Benz Circle, MG Road, Vijayawada, Andhra Pradesh", "Fast-track", "Motorcycle", "Red / Maroon", 3, "No Helmet Detected", ""),
            ("RPT-2026-1008", "AP16CD8899", "Obstructing Emergency Vehicle", "blocking_emergency", "Blocking Ambulance / Fire Tender", "MV Act Sec. 194E (₹10,000)", 10000, 0.86, 84, 16.5105, 80.6162, "Vijayawada", "Pandit Nehru Bus Station Corridor, Vijayawada", "Review", "Car", "White", 1, "N/A", "blocked the ambulance near bus stand"),
            ("RPT-2026-1009", "AP16EF4421", "Unauthorized / Fake Official Sticker", "unauthorized_sticker", "Misuse of POLICE / GOVT / PRESS Emblem", "MV Act Sec. 177 / IPC 171 / AP Rules (₹2,000)", 2000, 0.78, 64, 16.5068, 80.6445, "Vijayawada", "Eluru Road Junction, Vijayawada, Andhra Pradesh", "Verify", "Car", "White", 1, "N/A", "fake POLICE sticker on windshield"),
            ("RPT-2026-1010", "AP16GH6060", "Wrong-Side Driving", "wrong_side_driving", "Driving Against Traffic Flow", "MV Act Sec. 184 (Dangerous Driving, ₹5,000)", 5000, 0.95, 89, 16.5150, 80.6320, "Vijayawada", "Besant Road One-Way, Vijayawada, Andhra Pradesh", "Fast-track", "Motorcycle", "Yellow / Gold", 2, "Helmet Presumed", ""),
            ("RPT-2026-1011", "AP16JK2045", "Modified / Loud Exhaust Silencer", "loud_silencer", "Noise Pollution & Altered Exhaust", "MV Act Sec. 190(2) / CMVR 120 (₹10,000)", 10000, 0.81, 79, 16.4995, 80.6560, "Vijayawada", "Nirmala Convent Junction, Vijayawada, Andhra Pradesh", "Review", "Motorcycle", "Black", 1, "Helmet Presumed", "loud silencer bullet pataka"),
            ("RPT-2026-1012", "AP16LM7788", "Riding Without Helmet", "helmetless_riding", "Protective Headgear Violation", "MV Act Sec. 129 / 194D (₹1,000)", 1000, 0.96, 93, 16.5082, 80.6488, "Vijayawada", "PVP Square, MG Road, Vijayawada, Andhra Pradesh", "APPROVED", "Motorcycle", "Blue", 2, "No Helmet Detected", ""),
        ]

        for idx, s in enumerate(samples):
            (
                rid, plate, viol, vid, subtype, fine_sec, fine_amt, conf, auth_score,
                lat, lng, dist, addr, status, vtype, vcolor, pcount, hstatus, claimed
            ) = s
            ts = (now - timedelta(hours=(14 - idx))).isoformat(timespec="seconds")
            ts_human = (now - timedelta(hours=(14 - idx))).strftime("%Y-%m-%d %H:%M:%S IST")
            media_path, ann_path = _create_demo_evidence_images(rid, plate, viol, dist)
            flags = ["verify carefully"] if auth_score < 70 else ["Camera EXIF verified", "Location Tier A (<=50m)"]
            desc = (
                f"A {vcolor.lower()} {vtype.lower()} bearing registration {plate} was detected committing "
                f"'{viol}' at {addr}.\nAutomated AI evidence pack recorded {pcount} person(s) with authenticity {auth_score}/100."
            )
            conn.execute(
                """
                INSERT INTO reports (
                    id, plate, violation, violation_id, subtype, fine_section, fine_amount_inr,
                    confidence, authenticity, authenticity_flags_json,
                    lat, lng, accuracy_m, location_source, location_tier, location_confidence,
                    address, district, media_path, annotated_path, media_type,
                    vehicle_type, vehicle_color, vehicle_make, person_count, helmet_status,
                    incident_datetime, description, detections_json, citizen_claimed,
                    inference_mode, demo_banner, analysis_step, confirmed, status, reporter_fp,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid, plate, viol, vid, subtype, fine_sec, fine_amt,
                    conf, auth_score, json.dumps(flags),
                    lat, lng, 11.5, "exif+device" if auth_score >= 70 else "device",
                    "A" if auth_score >= 70 else "B",
                    "high" if auth_score >= 70 else "medium",
                    addr, dist, media_path, ann_path, "image",
                    vtype, vcolor, f"{vtype} (Standard)", pcount, hstatus,
                    ts_human, desc, json.dumps([{"label": viol, "kind": "violation", "confidence": conf, "box": [250, 165, 550, 395]}]),
                    claimed, "DEMO_MODE", "DEMO MODE — Seeded Demonstration Evidence",
                    "done", 1, status, f"seed-fp-{idx % 4}", ts, ts,
                ),
            )

        # Create 2 issued challans for the APPROVED reports (one ISSUED, one UNDER REVIEW with defence petition)
        knl_officer = conn.execute("SELECT * FROM users WHERE username = 'officer_kurnool'").fetchone()
        vja_officer = conn.execute("SELECT * FROM users WHERE username = 'officer_vijayawada'").fetchone()

        for cid, rid, plate, officer, dist, viol, fine_sec, fine_amt, addr, cstatus in [
            ("AP-CHK-2026-0001", "RPT-2026-1006", "AP21LM5520", knl_officer, "Kurnool", "Riding Without Helmet", "MV Act Sec. 129 / 194D (₹1,000)", 1000, "C Camp Centre, Kurnool, Andhra Pradesh", "ISSUED"),
            ("AP-CHK-2026-0002", "RPT-2026-1012", "AP16LM7788", vja_officer, "Vijayawada", "Riding Without Helmet", "MV Act Sec. 129 / 194D (₹1,000)", 1000, "PVP Square, MG Road, Vijayawada, Andhra Pradesh", "UNDER REVIEW"),
        ]:
            en, te, hi = draft_challan_texts(
                challan_id=cid,
                plate=plate,
                violation=viol,
                fine_section=fine_sec,
                fine_amount_inr=fine_amt,
                district=dist,
                address=addr,
                incident_datetime=now.strftime("%Y-%m-%d %H:%M:%S IST"),
                officer_name=officer["name"],
                officer_badge=officer["badge_id"],
            )
            conn.execute(
                """
                INSERT INTO challans (
                    id, report_id, plate, officer_id, officer_name, officer_badge, device_fp,
                    district, violation, fine_section, fine_amount_inr, text_en, text_te, text_hi,
                    status, issued_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid, rid, plate, officer["id"], officer["name"], officer["badge_id"],
                    f"tablet-{dist.lower()}-01", dist, viol, fine_sec, fine_amt, en, te, hi,
                    cstatus, now_iso, now_iso,
                ),
            )
            log_audit(
                conn,
                actor_id=officer["id"],
                actor_name=officer["name"],
                actor_role=officer["role"],
                device_fp=f"tablet-{dist.lower()}-01",
                action="ISSUE_CHALLAN",
                target_type="challan",
                target_id=cid,
                details={"report_id": rid, "plate": plate, "status": "ISSUED"},
                created_at=now_iso,
            )

        # Add a sample defence petition for AP-CHK-2026-0002
        conn.execute(
            """
            INSERT INTO defence_cases (id, challan_id, reason, evidence_path, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "DEF-2026-0001",
                "AP-CHK-2026-0002",
                "Plate misread: my vehicle AP16LM7788 was parked in Guntur at this time (attach toll receipt).",
                "",
                "OPEN",
                now_iso,
                now_iso,
            ),
        )
        log_audit(
            conn,
            actor_id=None,
            actor_name="Citizen (AP16LM7788)",
            actor_role="CITIZEN",
            device_fp="citizen-web",
            action="CITIZEN_DEFENCE",
            target_type="challan",
            target_id="AP-CHK-2026-0002",
            details={"defence_id": "DEF-2026-0001", "status": "UNDER REVIEW"},
            created_at=now_iso,
        )
