"""Comprehensive ChallanKarta test suite covering ALL violation rules, evidence gates,
emergency incidents, multi-frame video plate scanning, and Anitha Devi unlimited QA quota.

Run safely (isolated temp DB & uploads dir, never mutates live data):
    python tests/test_all_violations_and_incidents.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_suite() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ck_all_tests_"))
    os.environ["CHALLANKARTA_DATA_DIR"] = str(tmp / "data")
    os.environ["CHALLANKARTA_DB_PATH"] = str(tmp / "data" / "test.db")
    os.environ["CHALLANKARTA_UPLOADS_DIR"] = str(tmp / "uploads")

    passed: list[str] = []
    try:
        from fastapi.testclient import TestClient

        from backend.ai_engine import (
            _is_violation_allowed_for_vehicle,
            evaluate_evidence_sufficiency,
        )
        from backend.auth import create_access_token
        from backend.database import db_session, load_config_json
        from backend.geo import _PETRO_CACHE, find_nearby_petrol_and_tolls
        from backend.incident_detector import analyze_incident_media
        from backend.main import app
        from backend.notifier import place_ai_voice_call, send_sos_email
        from backend.ratelimit import check_and_increment_rate_limit, get_reporter_status

        # ------------------------------------------------------------------
        # 1. Verify ALL violation catalog entries exist & obey vehicle guards
        # ------------------------------------------------------------------
        catalog = {v["id"]: v for v in load_config_json("violations.json")["violations"]}
        required_ids = {
            "helmetless_riding",
            "triple_riding",
            "wrong_side_driving",
            "phone_use",
            "wrong_parking",
            "blocking_emergency",
            "unauthorized_sticker",
            "loud_silencer",
            "signal_jumping",
            "hit_and_run",
            "rash_driving",
            "unclassified_review",
        }
        missing = required_ids - set(catalog.keys())
        assert not missing, f"Missing violations in catalog: {missing}"

        # Helmet & triple-riding strictly forbidden on enclosed/heavy vehicles
        for vtype in ("Car", "Bus", "Truck", "Van", "Auto", "SUV", "Sedan", "Hatchback", "Ambulance"):
            assert not _is_violation_allowed_for_vehicle("helmetless_riding", vtype), f"Helmet leaked onto {vtype}"
            assert not _is_violation_allowed_for_vehicle("triple_riding", vtype), f"Triple riding leaked onto {vtype}"
            assert _is_violation_allowed_for_vehicle("wrong_parking", vtype)
            assert _is_violation_allowed_for_vehicle("phone_use", vtype)
            assert _is_violation_allowed_for_vehicle("blocking_emergency", vtype)
            assert _is_violation_allowed_for_vehicle("hit_and_run", vtype)
            assert _is_violation_allowed_for_vehicle("rash_driving", vtype)

        # Allowed on two-wheelers
        for tw in ("Motorcycle", "Scooter", "Motorbike", "Bicycle"):
            assert _is_violation_allowed_for_vehicle("helmetless_riding", tw), f"Helmet blocked on {tw}"
            assert _is_violation_allowed_for_vehicle("triple_riding", tw), f"Triple blocked on {tw}"
        passed.append("1. Catalog completeness & strict two-wheeler helmet guards")

        # ------------------------------------------------------------------
        # 2. Evidence sufficiency gate across all context-sensitive violations
        # ------------------------------------------------------------------
        # (a) Blocking ambulance photo vs video
        e_amb_img = evaluate_evidence_sufficiency(
            is_video=False, violation_id="blocking_emergency", vehicle_type="Car",
            primary_box=[100, 100, 300, 260],
            all_vehicles=[{"label": "Car", "box": [100, 100, 300, 260]}, {"label": "Car", "box": [120, 140, 290, 290]}],
            persons=[], riders=[],
        )
        e_amb_vid = evaluate_evidence_sufficiency(
            is_video=True, violation_id="blocking_emergency", vehicle_type="Car",
            primary_box=[100, 100, 300, 260],
            all_vehicles=[{"label": "Car", "box": [100, 100, 300, 260]}],
            persons=[], riders=[],
        )
        assert e_amb_img["request_video"] is True and e_amb_img["vehicle_occlusion"] is True
        assert e_amb_vid["request_video"] is False

        # (b) Pushing / walking bike without helmet -> evaluate_evidence_sufficiency detects possible_pushing_bike=True
        # (and pipeline clears helmetless_riding to NO_VIOLATION!)
        e_push = evaluate_evidence_sufficiency(
            is_video=False, violation_id="helmetless_riding", vehicle_type="Motorcycle",
            primary_box=[200, 200, 320, 360],
            all_vehicles=[{"label": "Motorcycle", "box": [200, 200, 320, 360]}],
            persons=[{"box": [290, 150, 360, 365]}], riders=[{"box": [290, 150, 360, 365]}],
        )
        assert e_push["possible_pushing_bike"] is True and e_push["request_video"] is False

        # (c) Out-of-fuel / stationary bike keyword -> possible_pushing_bike=True, no video/fine penalty!
        e_fuel_txt = evaluate_evidence_sufficiency(
            is_video=False, violation_id="helmetless_riding", vehicle_type="Scooter",
            primary_box=[200, 200, 320, 360],
            all_vehicles=[{"label": "Scooter", "box": [200, 200, 320, 360]}],
            persons=[{"box": [225, 130, 295, 310]}], riders=[{"box": [225, 130, 295, 310]}],
            citizen_claimed="bike out of fuel pushing to petrol pump",
        )
        assert e_fuel_txt["possible_pushing_bike"] is True and e_fuel_txt["request_video"] is False

        # (d) Active straddling rider -> OK_TO_FINE
        e_ride = evaluate_evidence_sufficiency(
            is_video=False, violation_id="helmetless_riding", vehicle_type="Motorcycle",
            primary_box=[200, 200, 320, 360],
            all_vehicles=[{"label": "Motorcycle", "box": [200, 200, 320, 360]}],
            persons=[{"box": [225, 130, 295, 310]}], riders=[{"box": [225, 130, 295, 310]}],
        )
        assert e_ride["request_video"] is False

        # (e) Wrong-side photo vs video, Signal jumping photo vs video, Occluded parking
        assert evaluate_evidence_sufficiency(
            is_video=False, violation_id="wrong_side_driving", vehicle_type="Car",
            primary_box=[10, 10, 100, 100], all_vehicles=[{"label": "Car", "box": [10, 10, 100, 100]}], persons=[], riders=[],
        )["request_video"] is True
        assert evaluate_evidence_sufficiency(
            is_video=True, violation_id="wrong_side_driving", vehicle_type="Car",
            primary_box=[10, 10, 100, 100], all_vehicles=[{"label": "Car", "box": [10, 10, 100, 100]}], persons=[], riders=[],
        )["request_video"] is False
        assert evaluate_evidence_sufficiency(
            is_video=False, violation_id="signal_jumping", vehicle_type="Car",
            primary_box=[10, 10, 100, 100], all_vehicles=[{"label": "Car", "box": [10, 10, 100, 100]}], persons=[], riders=[],
        )["request_video"] is True
        assert evaluate_evidence_sufficiency(
            is_video=False, violation_id="wrong_parking", vehicle_type="Car",
            primary_box=[100, 100, 280, 260],
            all_vehicles=[{"label": "Car", "box": [100, 100, 280, 260]}, {"label": "Truck", "box": [140, 130, 320, 280]}],
            persons=[], riders=[],
        )["request_video"] is True
        passed.append("2. Evidence sufficiency gate (ambulance, pushing bike, wrong-side, signal, occluded parking)")

        # ------------------------------------------------------------------
        # 3. Incident detector: Fire, Flood, Medical, Collision, Road Block
        # ------------------------------------------------------------------
        fire_img = np.zeros((240, 320, 3), dtype=np.uint8)
        fire_img[:, :] = (0, 140, 255)
        fire_p = tmp / "fire.jpg"
        cv2.imwrite(str(fire_p), fire_img)
        r_fire = analyze_incident_media(media_path=fire_p, description="car burning", run_caption_ocr=False)
        assert r_fire["incident_category"] == "vehicle_fire" and r_fire["severity"] == "CRITICAL"

        r_flood = analyze_incident_media(media_path=None, description="heavy flood waterlogged road")
        assert r_flood["incident_category"] == "natural_disaster_flood" and r_flood["auto_route_to_sos"] is True

        r_med = analyze_incident_media(media_path=None, description="pedestrian unconscious bleeding on road")
        assert r_med["incident_category"] == "medical_emergency" and r_med["severity"] == "CRITICAL"

        r_col = analyze_incident_media(media_path=None, description="two cars head on collision crash")
        assert r_col["incident_category"] == "accident_collision" and r_col["auto_route_to_sos"] is True

        r_blk = analyze_incident_media(media_path=None, description="no petrol breakdown road block")
        assert r_blk["incident_category"] == "road_blockage" and r_blk["is_emergency_incident"] is True
        passed.append("3. Incident detector (fire, flood, medical, collision, road blockage)")

        # ------------------------------------------------------------------
        # 4. Notification safety guard (112) + mocked SMTP email with attachment
        # ------------------------------------------------------------------
        with patch.dict(os.environ, {
            "TWILIO_ACCOUNT_SID": "ACtest", "TWILIO_AUTH_TOKEN": "tok",
            "TWILIO_FROM_NUMBER": "+15005550006", "SOS_ALERT_PHONE": "112",
        }):
            assert place_ai_voice_call({"district": "Vizag", "ai_analysis": {}})["status"] == "BLOCKED_SAFETY"

        with patch.dict(os.environ, {
            "SMTP_HOST": "smtp.example.com", "SMTP_PORT": "587",
            "SMTP_USER": "u@example.com", "SMTP_PASS": "pw",
            "SMTP_FROM": "u@example.com", "SOS_ALERT_EMAILS": "ops@example.com",
        }), patch("backend.notifier.smtplib.SMTP") as mock_smtp:
            inst = MagicMock()
            mock_smtp.return_value.__enter__.return_value = inst
            em = send_sos_email({
                "sos_id": "SOS-T1", "district": "Vizag", "address": "NAD",
                "lat": 17.74, "lng": 83.23, "reporter_name": "QA", "reporter_phone": "9000000000",
                "description": "Test", "dispatched_station": "NAD Desk", "distance_km": 0.5,
                "ai_analysis": {"accident_type": "Vehicle Fire / Smoke Hazard", "severity": "CRITICAL"},
                "nearest_toll": {"name": "Toll", "distance_km": 3.0},
                "nearest_pump": {"name": "Pump", "distance_km": 1.0},
                "plate": "AP40JS5558",
                "detected_violations": [{"name": "Hit & Run", "fine_section": "BNS 106"}],
            }, media_abs=fire_p)
            assert em["status"] == "SENT" and inst.send_message.called
        passed.append("4. Safety guard (112 BLOCKED_SAFETY) & mocked SMTP attachment delivery")

        # ------------------------------------------------------------------
        # 5. PetroFill spatial cache & Toll Plaza highlight
        # ------------------------------------------------------------------
        _PETRO_CACHE.clear()
        p1 = find_nearby_petrol_and_tolls(15.834, 78.046)
        p2 = find_nearby_petrol_and_tolls(15.834, 78.046)
        assert p1["cache_hit"] is False and p2["cache_hit"] is True
        assert p1["nearest_toll"]["highlighted"] is True
        assert "1033" in p1["toll_aid_note"]
        passed.append("5. PetroFill spatial cache & highlighted NHAI 1033 Toll Plaza")

        # ------------------------------------------------------------------
        # 6. Anitha Devi (anitha_vja) unlimited QA quota (even past 20/day!)
        # ------------------------------------------------------------------
        with TestClient(app) as client:
            with db_session() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO daily_rate_limits (fp, day, count) VALUES ('citizen:anitha_vja', ?, 999)",
                    (time.strftime("%Y-%m-%d"),),
                )
            st_ani = get_reporter_status("qa-fp", citizen_username="anitha_vja")
            assert st_ani["unlimited"] is True and st_ani["daily_limit"] == -1
            assert st_ani["daily_remaining"] >= 999999
            rl_ani = check_and_increment_rate_limit("qa-fp", citizen_username="anitha_vja")
            assert rl_ani["unlimited"] is True
            passed.append("6. Anitha Devi (anitha_vja) unlimited QA quota verified past 999 uploads")

            # ------------------------------------------------------------------
            # 7. Real confirm gates (NEEDS_MORE_EVIDENCE 409 -> manual_review_only=true 200)
            # ------------------------------------------------------------------
            with db_session() as conn:
                u = conn.execute("SELECT id, username, role, district, name FROM users LIMIT 1").fetchone()
                tok = create_access_token({"sub": u["username"], "role": u["role"], "uid": u["id"], "district": u["district"], "name": u["name"]})
                conn.execute(
                    """
                    INSERT INTO reports (
                        id, plate, violation, violation_id, lat, lng, location_tier, address, district,
                        media_path, media_type, status, is_evidence_valid, is_ai_blocked,
                        evidence_decision_json, complaints_json, confirmed, reporter_fp, created_at, updated_at
                    ) VALUES ('RPT-QA-EV', 'AP39KZ7064', 'Obstructing Emergency Vehicle', 'blocking_emergency',
                              15.83, 78.04, 'B', 'NH-44', 'Kurnool', '/uploads/media/x.jpg', 'image',
                              'NEEDS_MORE_EVIDENCE', 1, 0, ?, ?, 0, 'qa', '2026-12-21T10:00:00', '2026-12-21T10:00:00')
                    """,
                    (
                        json.dumps({"request_video": True, "evidence_reasons": ["Upload 5–10s video"]}),
                        json.dumps([{"item_id": "V1", "plate": "AP39KZ7064", "plate_detected": True, "violation_id": "blocking_emergency", "eligible_for_complaint": True}]),
                    ),
                )
            hdr = {"Authorization": f"Bearer {tok}", "X-Device-FP": "qa-fp"}
            assert client.post("/api/reports/RPT-QA-EV/confirm", headers=hdr).status_code == 409
            assert client.post("/api/reports/RPT-QA-EV/confirm-multiple", headers=hdr, json={"item_ids": ["V1"], "manual_review_only": False}).status_code == 409
            ok_man = client.post("/api/reports/RPT-QA-EV/confirm?manual_review_only=true", headers=hdr)
            assert ok_man.status_code == 200 and ok_man.json()["status"] == "NEEDS_MORE_EVIDENCE"
            passed.append("7. NEEDS_MORE_EVIDENCE API gate (409 block -> 200 manual review)")

            # ------------------------------------------------------------------
            # 8. Past / Fallback Location Guarantee (NEVER NEEDS_LOCATION!)
            # ------------------------------------------------------------------
            from backend.geo import fuse_location
            floc = fuse_location(
                device_lat=None, device_lng=None, device_accuracy_m=None,
                exif_lat=None, exif_lng=None, fallback_lat=17.6868, fallback_lng=83.2185,
            )
            assert floc["blocked"] is False and floc["tier"] == "C" and floc["lat"] == 17.6868, floc
            # Even with ALL args None -> default fallback, never blocked!
            floc_all_none = fuse_location(
                device_lat=None, device_lng=None, device_accuracy_m=None,
                exif_lat=None, exif_lng=None,
            )
            assert floc_all_none["blocked"] is False and floc_all_none["lat"] is not None, floc_all_none
            passed.append("8. Past & all-None location fallback guarantees zero NEEDS_LOCATION errors")

            # ------------------------------------------------------------------
            # 9. Guest & Expired-Token Auth Fallback (never 401 on upload!)
            # ------------------------------------------------------------------
            from starlette.requests import Request as StarletteRequest
            from backend.auth import require_uploader
            u_none = require_uploader(StarletteRequest({"type": "http", "headers": [(b"x-device-fp", b"qa-fp")]}))
            u_bad = require_uploader(StarletteRequest({"type": "http", "headers": [(b"authorization", b"Bearer bad.jwt"), (b"x-device-fp", b"qa-fp")]}))
            assert u_none["role"] == "CITIZEN" and u_bad["role"] == "CITIZEN"
            passed.append("9. Guest & expired-token upload fallback (zero 401 errors)")

            # ------------------------------------------------------------------
            # 10. Selfie / Stationary / Pushing Bike / Live Irrelevant Cases -> NO_VIOLATION
            # ------------------------------------------------------------------
            from backend.ai_engine import _classify_persons_by_vehicle, analyze_media_pipeline
            # Pedestrian standing near parked motorcycle -> NOT classified as rider
            _, r_ped, o_ped, p_ped = _classify_persons_by_vehicle(
                [{"box": [50, 100, 140, 340], "confidence": 0.9}],
                [{"label": "Motorcycle", "box": [220, 200, 360, 360], "confidence": 0.9}],
            )
            assert len(r_ped) == 0 and len(p_ped) == 1
            # Car occupant inside car -> occupant, NOT rider
            _, r_car, o_car, _ = _classify_persons_by_vehicle(
                [{"box": [140, 120, 220, 240], "confidence": 0.9}],
                [{"label": "Car", "box": [100, 100, 320, 280], "confidence": 0.9}],
            )
            assert len(r_car) == 0 and len(o_car) == 1

            # Live selfie / indoor photo -> ai_score=0, NO_VIOLATION, NOT_CONSIDERED
            live_img = np.full((240, 320, 3), 128, dtype=np.uint8)
            live_p = tmp / "live_selfie.jpg"
            cv2.imwrite(str(live_p), live_img)
            res_live = analyze_media_pipeline(
                report_id="RPT-LIVE-QA", media_path=live_p,
                device_lat=None, device_lng=None, device_accuracy_m=None,
                claimed_time=None, is_live_capture=True,
            )
            assert res_live["is_ai_blocked"] is False and res_live["ai_score"] == 0
            assert res_live["status"] == "NO_VIOLATION" and res_live["relevance_status"] == "NOT_CONSIDERED"

            # Stationary / pushing bike claim -> NO_VIOLATION, fine=0
            res_stat = analyze_media_pipeline(
                report_id="RPT-STAT-QA", media_path=live_p,
                device_lat=16.57, device_lng=82.00, device_accuracy_m=15.0,
                claimed_time=None, citizen_claimed="selfie posing with stationary parked bike",
                is_live_capture=True,
            )
            assert res_stat["status"] == "NO_VIOLATION" and res_stat["fine_amount_inr"] == 0
            passed.append("10. Selfie, stationary bike, pedestrian, car-occupant & live-irrelevant -> NO_VIOLATION")

            # ------------------------------------------------------------------
            # 11. Animated / Movie / CGI filter (Thor / Marvel / letterbox)
            # ------------------------------------------------------------------
            cgi_vid = tmp / "cgi_movie.avi"
            vw_c = cv2.VideoWriter(str(cgi_vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
            for k in range(6):
                fr = np.zeros((240, 320, 3), dtype=np.uint8)  # black letterbox top/bottom
                fr[50:190, :] = (255, 180, 0) if k % 2 == 0 else (0, 20, 255)
                vw_c.write(fr)
            vw_c.release()
            r_cgi = analyze_incident_media(media_path=cgi_vid, description="Thor flying scenes", max_frames=6, run_caption_ocr=False)
            assert r_cgi["is_fictional_or_animated"] is True and r_cgi["auto_route_to_sos"] is False and r_cgi["fire_detected"] is False
            passed.append("11. Animated / Movie / CGI clip blocked from false Police SOS")

            # ------------------------------------------------------------------
            # 9. Video Pixel AI Forensics (real camera noise vs synthetic FFT/chroma)
            # ------------------------------------------------------------------
            from backend.ai_detector import detect_ai_or_edited_image
            rng = np.random.default_rng(42)
            base_luma = np.clip(110 + rng.normal(0, 6, (240, 320, 1)), 0, 255).astype(np.uint8)
            real_fr = np.repeat(base_luma, 3, axis=2)  # correlated camera-like luma without chroma artifacts
            ai_real = detect_ai_or_edited_image(img_bgr=real_fr, is_video=True)
            assert ai_real["submission_blocked"] is False, ai_real

            # Synthetic periodic grid + high chroma-to-luma artifacts
            yy, xx = np.indices((256, 256))
            syn_fr = np.zeros((256, 256, 3), dtype=np.uint8)
            syn_fr[:, :, 0] = ((xx % 4 == 0) * 180 + (yy % 4 == 0) * 60).clip(0, 255)
            syn_fr[:, :, 1] = ((xx % 8 == 0) * 200).clip(0, 255)
            syn_fr[:, :, 2] = ((yy % 4 == 0) * 220).clip(0, 255)
            ai_syn = detect_ai_or_edited_image(img_bgr=syn_fr, is_video=True)
            assert ai_syn["ai_score"] > ai_real["ai_score"], (ai_syn, ai_real)
            passed.append(f"12. Video pixel AI forensics (real={ai_real['ai_score']} vs synthetic={ai_syn['ai_score']})")

            # ------------------------------------------------------------------
            # 10. Multi-frame synthetic video Fire & Flood detection
            # ------------------------------------------------------------------
            fire_vid = tmp / "fire_test.avi"
            vw = cv2.VideoWriter(str(fire_vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
            for k in range(8):
                fr = np.zeros((240, 320, 3), dtype=np.uint8)
                fr[60 + (k % 3) * 10:210, 60:260] = (0, 140, 255)  # flickering flame
                fr[:70, :] = (180, 180, 180)  # smoke band
                vw.write(fr)
            vw.release()
            rv_fire = analyze_incident_media(media_path=fire_vid, max_frames=6, run_caption_ocr=False)
            assert rv_fire["is_video"] is True and rv_fire["fire_detected"] is True
            assert rv_fire["incident_category"] == "vehicle_fire" and rv_fire["auto_route_to_sos"] is True
            passed.append("13. Multi-frame video Fire/Smoke flickering detection")

            # ------------------------------------------------------------------
            # 14. Real hit-and-run video E2E (if present in workspace/args)
            # ------------------------------------------------------------------
            sample_vid = os.getenv("CK_TEST_HITRUN_VIDEO", "")
            if sample_vid and Path(sample_vid).exists():
                with patch.dict(os.environ, {
                    "SMTP_HOST": "smtp.example.com", "SMTP_PORT": "587",
                    "SMTP_USER": "u@example.com", "SMTP_PASS": "pw",
                    "SMTP_FROM": "u@example.com", "SOS_ALERT_EMAILS": "police@example.com",
                }), patch("backend.notifier.smtplib.SMTP") as mock_smtp:
                    inst = MagicMock()
                    mock_smtp.return_value.__enter__.return_value = inst
                    with open(sample_vid, "rb") as fh:
                        ur = client.post(
                            "/api/reports/analyze",
                            headers=hdr,
                            data={"device_lat": "17.744", "device_lng": "83.232", "device_fp": "qa-fp", "auto_send_sos": "true"},
                            files={"files": ("hitrun.mp4", fh, "video/mp4")},
                        )
                    assert ur.status_code == 200, ur.text
                    rid = ur.json()["report_id"]
                    st = None
                    for _ in range(160):
                        st = client.get(f"/api/reports/{rid}/status").json()
                        if st.get("analysis_step") in ("done", "error"):
                            break
                        time.sleep(0.25)
                    assert st and st["analysis_step"] == "done", f"Bad step: {st.get('analysis_step') if st else None} err={st.get('analysis_error') if st else None}"
                    assert not st["is_ai_blocked"]
                    assert st["plate"].startswith("AP") and st["plate"] != "UNREADABLE", f"Expected real AP plate, got: {st['plate']}"
                    assert st["incident_analysis"]["incident_category"] == "hit_and_run"
                    assert st["incident_analysis"]["flood_detected"] is False
                    assert st["auto_sos_id"]
                    sd = client.get(f"/api/sos/{st['auto_sos_id']}").json()
                    assert sd["notifications"]["email"]["status"] == "SENT"
                    passed.append(f"14. Real hit-and-run video E2E (plate={st['plate']}, sos={st['auto_sos_id']}, email=SENT)")

        print("\n=== ALL TESTS PASSED ===")
        for p in passed:
            print(f"  ✓ {p}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    _run_suite()
