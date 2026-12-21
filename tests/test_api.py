"""End-to-end verification tests for ChallanKarta backend, AI pipeline, auth scoping, and citizen portal."""

from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

# Use an isolated test SQLite DB so dev seeded DB stays clean
os.environ.setdefault("CHALLANKARTA_ENV", "test")

from backend.database import DATA_DIR, DB_PATH, db_session  # noqa: E402
from backend.main import app  # noqa: E402


def _make_sample_jpeg(color=(45, 70, 120), with_exif: bool = False) -> bytes:
    img = Image.new("RGB", (640, 420), color=color)
    draw = ImageDraw.Draw(img)
    draw.rectangle([200, 140, 440, 320], fill=(20, 20, 20))
    draw.rectangle([260, 250, 380, 290], fill=(245, 245, 245))
    draw.text((272, 262), "AP21AB1234", fill=(10, 10, 10))
    buf = io.BytesIO()
    if with_exif:
        exif = Image.Exif()
        exif[271] = "OnePlus"   # Make
        exif[272] = "CPH2447"   # Model
        img.save(buf, format="JPEG", quality=85, exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    if DB_PATH.exists():
        DB_PATH.unlink()
    with TestClient(app) as c:
        yield c


def _login(client: TestClient, username: str, password: str = "traffic123", device_fp: str = "test-tab-1"):
    r = client.post(
        "/api/auth/login",
        json={
            "username": username,
            "password": password,
            "device_fp": device_fp,
            "cf_turnstile_token": "test-turnstile-token",
        },
    )
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def _citizen_login(client: TestClient, username: str = "ravi_knl", password: str = "citizen123"):
    r = client.post(
        "/api/citizen/login",
        json={"username": username, "password": password, "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX"},
    )
    assert r.status_code == 200, r.text
    return r.json()


def test_frontend_pages_serve_200(client: TestClient):
    for path in ["/", "/capture", "/login", "/dashboard", "/review", "/citizen", "/defence", "/challan", "/vehicle", "/sos", "/petrofill", "/radar"]:
        res = client.get(path)
        assert res.status_code == 200, f"Failed serving {path}"
        assert "ChallanKarta" in res.text

    man = client.get("/manifest.webmanifest")
    assert man.status_code == 200 and "ChallanKarta" in man.text
    sw = client.get("/sw.js")
    assert sw.status_code == 200 and "challankarta" in sw.text

    gov_js = client.get("/assets/govbar.js").text
    assert "ck-gov-bar" not in gov_js
    assert "ck-a11y-open" not in gov_js
    assert "WebGL2" not in gov_js
    assert "ck-drawer-bars" not in gov_js
    assert "AP Verified" not in gov_js
    assert "PROTOTYPE" not in gov_js
    assert "Civic Prototype" not in gov_js
    assert "Jai Servana Bhava" in gov_js
    assert "26B25A4614" in gov_js
    assert "ck-drawer-open" in gov_js
    assert "ck-drawer-install" in gov_js
    assert "/vehicle" in gov_js and "/sos" in gov_js and "/petrofill" in gov_js and "/radar" in gov_js
    assert "sw.js" in gov_js
    assert "ck-theme-dd-btn" in gov_js
    assert "Light Mode" in gov_js and "Dark Mode" in gov_js
    assert "Purple Glass" not in gov_js
    assert "w-11 h-11 sm:w-12 sm:h-12" in gov_js

    dists = client.get("/api/config/districts").json()["districts"]
    assert len(dists) == 26
    assert any("Amalapuram" in d["name"] for d in dists)

    veh = client.get("/api/vehicle/basic?plate=RJ14AB1234").json()
    assert veh["plate"] == "RJ14AB1234"
    assert veh["state"] == "Rajasthan"
    assert "Jaipur" in veh["rto_office"]
    assert veh["owner_details_disclosed"] is False
    assert veh["manufacture_year"] >= 2016
    assert "insurance_status" in veh and "company_name" in veh

    ocr_scan = client.post(
        "/api/vehicle/ocr",
        files={"file": ("plate.jpg", _make_sample_jpeg(), "image/jpeg")},
    )
    assert ocr_scan.status_code == 200
    assert "plate_deblur" in ocr_scan.json()

    srv_info = client.get("/api/server/info")
    assert srv_info.status_code == 200
    assert srv_info.json()["lan_url"].startswith("http://")
    assert srv_info.json()["https_lan_url"].startswith("https://")
    assert srv_info.json()["threading"]["worker_threads"] >= 4
    assert srv_info.json()["threading"]["weights_present"]["helmet_best"] is True
    assert srv_info.json()["threading"]["weights_present"]["plate_best"] is True
    assert srv_info.json()["threading"]["weights_present"]["yolo11n_pose"] is True

    login_html = client.get("/login").text
    assert "challenges.cloudflare.com/turnstile" in login_html
    assert "Citizen Login" in login_html
    assert "Forgot Password" in login_html
    assert "Register Account" in login_html
    assert "ck-3d-dd" in login_html
    assert "Prototype" not in login_html

    dash_html = client.get("/").text
    assert "idb_store.js" in dash_html
    assert "ck-fly-into-box" in dash_html
    assert "ck-3d-dd" in dash_html
    assert "ck-scan-beam" in dash_html
    assert "ck-locked-field" in dash_html
    assert "Toll-Gate ANPR Deblur Filter" in dash_html
    assert "hidden lg:block" in dash_html
    assert "Official Sticker Verifier" not in dash_html
    assert "dash-claimed" not in dash_html  # Pre-upload optional note removed
    assert "dash-post-note" in dash_html    # Post-upload additional info shown only after upload
    assert "Live Emergency SOS" in dash_html
    assert "Login Required" not in dash_html
    assert "Bronze" in dash_html
    assert "Platinum" in dash_html

    capture_html = client.get("/capture").text
    assert "toggleLiveAI" in capture_html
    assert "ck-scan-beam" in capture_html
    assert "ck-locked-field" in capture_html
    assert "hidden lg:block" in capture_html
    assert "All Covered Violations" in capture_html

    accel_js = client.get("/assets/accel.js")
    assert accel_js.status_code == 200
    assert "WebAssembly.instantiate" in accel_js.text

    stats = client.get("/api/public/stats")
    assert stats.status_code == 200
    assert stats.json()["total_reports"] >= 12


def test_turnstile_required_and_register_locked(client: TestClient):
    missing_cap = client.post(
        "/api/auth/login",
        json={"username": "officer_kurnool", "password": "traffic123"},
    )
    assert missing_cap.status_code == 400

    anon_reg = client.post(
        "/api/auth/register",
        json={
            "username": "rogue",
            "password": "password123",
            "name": "Rogue",
            "badge_id": "X1",
            "district": "Kurnool",
            "email": "r@example.com",
            "phone": "9999999999",
        },
    )
    assert anon_reg.status_code == 401


def test_live_ai_websocket_stream(client: TestClient):
    frame = _make_sample_jpeg()
    with client.websocket_connect("/ws/live-detect") as ws:
        ws.send_bytes(frame)
        msg = ws.receive_json()
        assert "detections" in msg
        assert "narration" in msg
        assert msg["frame_width"] == 640


def test_district_scoping_and_supervisor_toggle(client: TestClient):
    knl_token = _login(client, "officer_kurnool", device_fp="knl-tablet-01")
    vja_token = _login(client, "officer_vijayawada", device_fp="vja-tablet-02")
    sup_token = _login(client, "supervisor_ap", device_fp="sup-desk-01")

    knl_list = client.get("/api/reports", headers={"Authorization": f"Bearer {knl_token}"}).json()
    assert knl_list["total"] == 6
    assert all(r["district"] == "Kurnool" for r in knl_list["items"])

    vja_list = client.get("/api/reports", headers={"Authorization": f"Bearer {vja_token}"}).json()
    assert vja_list["total"] == 6
    assert all(r["district"] == "Vijayawada" for r in vja_list["items"])

    # Officer cannot view or approve outside their district
    forbidden = client.get("/api/reports/RPT-2026-1007", headers={"Authorization": f"Bearer {knl_token}"})
    assert forbidden.status_code == 403

    # Officer cannot bypass with all_locations=true
    still_knl = client.get("/api/reports?all_locations=true", headers={"Authorization": f"Bearer {knl_token}"}).json()
    assert still_knl["total"] == 6

    # Supervisor sees all locations when toggled
    sup_all = client.get("/api/reports?all_locations=true", headers={"Authorization": f"Bearer {sup_token}"}).json()
    assert sup_all["total"] == 12
    assert sup_all["all_locations_active"] is True


def test_citizen_tiers_and_officer_privacy_toggle(client: TestClient):
    from backend.ratelimit import compute_citizen_tier

    assert compute_citizen_tier(10)["tier"] == "Bronze"
    assert compute_citizen_tier(100)["tier"] == "Silver"
    assert compute_citizen_tier(100)["daily_limit"] == 20
    assert compute_citizen_tier(500)["tier"] == "Gold"
    assert compute_citizen_tier(500)["daily_limit"] == 50
    assert compute_citizen_tier(1000)["tier"] == "Diamond"
    assert compute_citizen_tier(5000)["tier"] == "Platinum"
    assert compute_citizen_tier(5000)["unlimited"] is True

    # Separate Login vs Register: unknown account rejected in login mode (404), then registered cleanly
    no_acct = client.post(
        "/api/citizen/login",
        json={"username": "brand_new_ap", "password": "pw1234", "mode": "login", "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX"},
    )
    assert no_acct.status_code == 404
    reg_new = client.post(
        "/api/citizen/login",
        json={
            "username": "brand_new_ap",
            "password": "pw1234",
            "name": "Sai Kiran",
            "phone": "9876501234",
            "district": "Amalapuram (Konaseema)",
            "mode": "register",
            "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX",
        },
    )
    assert reg_new.status_code == 200, reg_new.text
    assert reg_new.json()["citizen"]["user_uid"].startswith("CK-USR-")
    assert reg_new.json()["citizen"]["district"] == "Amalapuram (Konaseema)"

    # Citizen login (Bronze & Silver) + Unique User ID + Mobile Login + Forgot Password
    r1 = client.post(
        "/api/citizen/login",
        json={"username": "ravi_knl", "password": "citizen123", "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX"},
    )
    assert r1.status_code == 200, r1.text
    cit_token = r1.json()["access_token"]
    uid1 = r1.json()["citizen"]["user_uid"]
    assert uid1.startswith("CK-USR-")
    assert r1.json()["citizen"]["tier"] == "Bronze"

    r2 = client.post(
        "/api/citizen/login",
        json={"username": "anitha_vja", "password": "citizen123", "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX"},
    )
    assert r2.status_code == 200
    uid2 = r2.json()["citizen"]["user_uid"]
    assert uid2.startswith("CK-USR-") and uid2 != uid1
    assert r2.json()["citizen"]["tier"] == "Silver"
    assert r2.json()["citizen"]["daily_limit"] == 20

    # Forgot password via Mobile Number + Login via Mobile Number
    fp_res = client.post(
        "/api/citizen/forgot-password",
        json={"identifier": "9900112233", "new_password": "newpass99", "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX"},
    )
    assert fp_res.status_code == 200, fp_res.text
    mob_login = client.post(
        "/api/citizen/login",
        json={"username": "9900112233", "password": "newpass99", "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX"},
    )
    assert mob_login.status_code == 200
    assert mob_login.json()["citizen"]["user_uid"] == uid1

    # Direct district-name login + officer profile update with hide_name_in_challan=True
    off_token = _login(client, "kurnool")
    prof = client.patch(
        "/api/officer/profile",
        headers={"Authorization": f"Bearer {off_token}"},
        json={
            "name": "Inspector Hidden Name",
            "badge_id": "AP-KNL-777",
            "district": "Kurnool",
            "hide_name_in_challan": True,
        },
    )
    assert prof.status_code == 200
    off_token = prof.json()["access_token"]

    # Citizen ravi_knl submits a report -> approved -> +1 point & inspector name masked on challan
    img_bytes = _make_sample_jpeg((80, 110, 60), with_exif=True)
    up = client.post(
        "/api/reports/analyze",
        headers={"Authorization": f"Bearer {cit_token}"},
        files=[("files", ("ravi.jpg", img_bytes, "image/jpeg"))],
        data={"device_lat": 15.8281, "device_lng": 78.0373, "citizen_claimed": "wrong parking"},
    )
    assert up.status_code == 200
    rid = up.json()["report_id"]
    assert up.json()["reporter_uid"] == uid1
    client.post(f"/api/reports/{rid}/confirm", headers={"Authorization": f"Bearer {cit_token}"})

    app_res = client.post(
        f"/api/reports/{rid}/approve",
        headers={"Authorization": f"Bearer {off_token}"},
        json={"plate_override": "AP21PRIV01"},
    )
    assert app_res.status_code == 200
    assert app_res.json()["citizen_reward"]["points"] == 15

    pub = client.get("/api/public/challans?plate=AP21PRIV01").json()
    assert pub["challans"][0]["officer_name"] == "Traffic Inspector (Identity Protected)"
    assert pub["challans"][0]["inspector_visible"] is False


def test_ai_pipeline_location_tier_d_to_b_and_zone_match(client: TestClient):
    img_bytes = _make_sample_jpeg()
    # Unauthenticated upload MUST be rejected (401)
    unauth = client.post(
        "/api/reports/analyze",
        files=[("files", ("evidence.jpg", img_bytes, "image/jpeg"))],
        data={"citizen_claimed": "parked in no parking zone"},
    )
    assert unauth.status_code == 401

    # Verify Amalapuram location resolves accurately (NOT Vijayawada) & MLA/MP sticker registry
    from backend.geo import lookup_district_offline
    dist_name, _ = lookup_district_offline(16.5787, 82.0061)
    assert "Amalapuram" in dist_name

    vip_auth = client.get("/api/vip/verify?plate=AP09PA0001&sticker_type=MP").json()
    assert vip_auth["plate_verified"] is True and vip_auth["sticker_status"] == "AUTHENTIC"
    vip_fake = client.get("/api/vip/verify?plate=AP28XX9999&sticker_type=MLA").json()
    assert vip_fake["plate_verified"] is False and vip_fake["sticker_status"] == "FAKE_UNAUTHORIZED"

    cit_token = _citizen_login(client, "anitha_vja", "citizen123")["access_token"]
    cit_hdr = {"Authorization": f"Bearer {cit_token}"}

    # Submit without GPS -> Tier D (NEEDS_LOCATION)
    up = client.post(
        "/api/reports/analyze",
        headers=cit_hdr,
        files=[("files", ("evidence.jpg", img_bytes, "image/jpeg"))],
        data={"citizen_claimed": "parked in no parking zone", "device_fp": "citizen-dev-a"},
    )
    assert up.status_code == 200, up.text
    rid = up.json()["report_id"]

    # Wait briefly for background task completion
    state = None
    for _ in range(40):
        st = client.get(f"/api/reports/{rid}/status").json()
        if st["analysis_step"] in ("done", "error"):
            state = st
            break
        time.sleep(0.25)

    assert state is not None
    assert state["analysis_step"] == "done", state.get("analysis_error")
    assert state["location_tier"] == "D"
    assert state["status"] == "NEEDS_LOCATION"
    assert state["violation_id"] == "wrong_parking"
    assert "vehicle_info" in state and state["vehicle_info"]["owner_details_disclosed"] is False
    assert "plate_deblur" in state and "filter_used" in state["plate_deblur"]

    # Confirm must be blocked while Tier D
    blocked = client.post(f"/api/reports/{rid}/confirm", headers=cit_hdr)
    assert blocked.status_code == 400

    # Patch location inside Kurnool Konda Reddy Fort No-Parking Zone (15.830, 78.037)
    patched = client.patch(
        f"/api/reports/{rid}/location",
        headers=cit_hdr,
        json={"lat": 15.830, "lng": 78.037, "accuracy_m": 12.0, "source": "device"},
    )
    assert patched.status_code == 200
    pdata = patched.json()
    assert pdata["district"] == "Kurnool"
    assert "Konda Reddy Fort" in pdata["zone_match"]
    assert pdata["status"] in ("Review", "Verify")  # Citizen-claimed never fast-tracks; no EXIF -> Verify
    assert pdata["authenticity"] < 70

    # Upload an image WITH camera EXIF + GPS -> authenticity >= 70 and status == 'Review'
    exif_bytes = _make_sample_jpeg((60, 90, 130), with_exif=True)
    up2 = client.post(
        "/api/reports/analyze",
        headers=cit_hdr,
        files=[("files", ("exif_evidence.jpg", exif_bytes, "image/jpeg"))],
        data={
            "citizen_claimed": "parked in no parking zone",
            "device_lat": 15.830,
            "device_lng": 78.037,
            "device_fp": "citizen-dev-exif",
        },
    )
    assert up2.status_code == 200
    rid2 = up2.json()["report_id"]
    st2 = client.get(f"/api/reports/{rid2}/status").json()
    assert st2["authenticity"] >= 70
    assert st2["status"] == "Review"

    # Confirm succeeds now
    conf = client.post(f"/api/reports/{rid}/confirm", headers=cit_hdr)
    assert conf.status_code == 200
    assert conf.json()["confirmed"] == 1

    # Approve by Kurnool officer -> Bilingual Challan + device_fp recorded
    knl_token = _login(client, "officer_kurnool", device_fp="knl-pad-99")
    app_res = client.post(
        f"/api/reports/{rid}/approve",
        headers={"Authorization": f"Bearer {knl_token}"},
        json={"plate_override": "AP21ZZ9999"},
    )
    assert app_res.status_code == 200, app_res.text
    challan = app_res.json()["challan"]
    assert challan["device_fp"] == "knl-pad-99"
    assert "CHALLANKARTA CIVIC ENFORCEMENT" in challan["text_en"]
    assert "PROTOTYPE" not in challan["text_en"]
    assert "చలాన్\u200cకర్త" in challan["text_te"]
    assert "Andhra Pradesh Traffic Police" not in challan["text_en"]

    # Public lookup + defence petition + officer revoke
    lookup = client.get("/api/public/challans?plate=AP21ZZ9999").json()
    assert len(lookup["challans"]) == 1
    cid = lookup["challans"][0]["id"]

    def_res = client.post(
        f"/api/challans/{cid}/defence",
        data={"reason": "Vehicle was at authorized service center with invoice."},
    )
    assert def_res.status_code == 200
    assert def_res.json()["status"] == "UNDER REVIEW"
    def_id = def_res.json()["defence_id"]

    res_rev = client.post(
        f"/api/defence/{def_id}/resolve",
        headers={"Authorization": f"Bearer {knl_token}"},
        json={"decision": "REVOKED", "notes": "Service receipt verified."},
    )
    assert res_rev.status_code == 200
    assert res_rev.json()["challan_status"] == "REVOKED"

    detail = client.get(f"/api/public/challans/{cid}").json()
    actions = [h["action"] for h in detail["status_history"]]
    assert actions == ["ISSUE_CHALLAN", "CITIZEN_DEFENCE", "REVOKED_CHALLAN"]


def test_reject_penalty_and_daily_rate_limit(client: TestClient):
    knl_token = _login(client, "officer_kurnool")
    # Reject RPT-2026-1003 and verify reporter penalty
    rej = client.post(
        "/api/reports/RPT-2026-1003/reject",
        headers={"Authorization": f"Bearer {knl_token}"},
        json={"reason": "blurry"},
    )
    assert rej.status_code == 200
    assert rej.json()["reporter_new_score"] == 90

    # Rate limit: 10 reports/day max for a device fingerprint (fresh citizen account on Starter tier = 10/day)
    flood_cit = client.post(
        "/api/citizen/login",
        json={"username": "flood_user", "password": "user1234", "name": "Flood Tester", "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX"},
    )
    assert flood_cit.status_code == 200
    flood_hdr = {"Authorization": f"Bearer {flood_cit.json()['access_token']}"}

    img_bytes = _make_sample_jpeg((120, 40, 40))
    for i in range(10):
        res = client.post(
            "/api/reports/analyze",
            headers=flood_hdr,
            files=[("files", (f"f{i}.jpg", img_bytes, "image/jpeg"))],
            data={"device_lat": 15.828, "device_lng": 78.037, "device_fp": "flood-device-1"},
        )
        assert res.status_code == 200, f"Unexpected failure at #{i}: {res.text}"

    blocked = client.post(
        "/api/reports/analyze",
        headers=flood_hdr,
        files=[("files", ("f11.jpg", img_bytes, "image/jpeg"))],
        data={"device_lat": 15.828, "device_lng": 78.037, "device_fp": "flood-device-1"},
    )
    assert blocked.status_code == 429


def test_sos_petrofill_and_v2v_radar(client: TestClient):
    # 1. Citizen triggers SOS near Kurnool with photo/video proof -> dispatched to Kurnool police -> officer ACKs
    sos_res = client.post(
        "/api/sos",
        data={
            "sos_type": "accident",
            "description": "Two-wheeler skid near NH-44 junction, ambulance needed",
            "lat": 15.8281,
            "lng": 78.0373,
            "reporter_name": "Kiran Test",
            "reporter_phone": "9876543210",
        },
        files={"file": ("crash_proof.jpg", _make_sample_jpeg((180, 40, 40)), "image/jpeg")},
    )
    assert sos_res.status_code == 200, sos_res.text
    sos_data = sos_res.json()
    assert sos_data["status"] == "DISPATCHED"
    assert sos_data["dispatched_station"]
    sos_id = sos_data["sos_id"]

    knl_token = _login(client, "officer_kurnool")
    q_res = client.get("/api/sos", headers={"Authorization": f"Bearer {knl_token}"})
    assert q_res.status_code == 200
    items = q_res.json()["items"]
    assert any(item["id"] == sos_id for item in items)

    ack_res = client.patch(f"/api/sos/{sos_id}/ack", headers={"Authorization": f"Bearer {knl_token}"})
    assert ack_res.status_code == 200
    assert ack_res.json()["status"] == "ACKNOWLEDGED"

    # 2. PetroFill nearby petrol pumps & toll gates locator
    petro = client.get("/api/nearby/petrol-toll?lat=16.5787&lng=82.0061")
    assert petro.status_code == 200, petro.text
    pj = petro.json()
    assert len(pj["petrol_pumps"]) >= 1
    assert len(pj["toll_gates"]) >= 1
    assert "help_answer" in pj and pj["nearest_pump"]["phone"]

    # 3. Dual-thread multi-user live proximity, privacy name-hiding >1km & escalating <= 1km alerts
    worker_js = client.get("/assets/v2v_worker.js")
    assert worker_js.status_code == 200 and "PROXIMITY_UPDATE" in worker_js.text
    gov_js = client.get("/assets/govbar.js").text
    assert "initGlobalV2VEngine" in gov_js and "v2v_worker.js" in gov_js
    assert "ck-du-meter" not in gov_js  # Certificate/points progress bar stays only on main screen
    assert "ck-du-id" in gov_js and "ck-v2v-stop-btn" in gov_js and "ck_v2v_logs" in gov_js
    assert "start({ allowGuest: true })" in gov_js
    radar_html = client.get("/radar").text
    assert "Auto Alert Active" in radar_html and "Tap to Enable Beep" not in radar_html
    assert "Proximity Alert Log" in radar_html and "Stop Beep" in radar_html

    # Register Rider A, then Rider C ~2.5 km away -> distant peer name MUST be hidden
    b1 = client.post(
        "/api/proximity/beacon",
        json={"device_id": "rider-a", "label": "Rider A", "lat": 16.57870, "lng": 82.00610, "speed_kmh": 42},
    )
    assert b1.status_code == 200
    assert b1.json()["threads"]["device_thread"].startswith("V2V-Device-")
    assert b1.json()["threads"]["location_thread"].startswith("V2V-Loc-")
    assert b1.json()["threads"]["device_thread_ident"] != b1.json()["threads"]["location_thread_ident"]

    b_far = client.post(
        "/api/proximity/beacon",
        json={"device_id": "rider-far", "label": "Secret Far Name", "lat": 16.60100, "lng": 82.00610, "speed_kmh": 40},
    )
    assert b_far.status_code == 200
    j_far = b_far.json()
    assert j_far["far_count"] >= 1
    assert j_far["close_peers"] == []
    assert all(o["label"] == "" and o["is_close"] is False for o in j_far["others"])

    # ~850m apart (within 1 km zone -> ZONE_1KM alert + name revealed)
    b_1km = client.post(
        "/api/proximity/beacon",
        json={"device_id": "rider-b", "label": "Rider B", "lat": 16.58635, "lng": 82.00610, "speed_kmh": 50},
    )
    assert b_1km.status_code == 200
    j_1km = b_1km.json()
    assert j_1km["proximity_alert"] is True
    assert j_1km["alert_level"] == "ZONE_1KM"
    assert j_1km["beep_interval_ms"] == 2200
    assert any(o["label"] == "Rider A" and o["is_close"] is True for o in j_1km["close_peers"])

    # ~533m apart (wait past flood interval -> moving closer -> NEAR_ZONE faster beep)
    import time as _t
    _t.sleep(0.42)
    b_533 = client.post(
        "/api/proximity/beacon",
        json={"device_id": "rider-b", "label": "Rider B", "lat": 16.58349, "lng": 82.00610, "speed_kmh": 52},
    )
    assert b_533.status_code == 200
    j_533 = b_533.json()
    assert 500 <= j_533["nearest_distance_m"] <= 560
    assert j_533["proximity_alert"] is True and j_533["collision_alert"] is True
    assert j_533["alert_level"] == "NEAR_ZONE"
    assert j_533["approaching"] is True
    assert j_533["beep_interval_ms"] in (1250, 1400)

    # Moving toward crash (~95m apart, closing fast -> CRASH_WARNING + crash_imminent True)
    _t.sleep(0.42)
    b_approach = client.post(
        "/api/proximity/beacon",
        json={"device_id": "rider-b", "label": "Rider B", "lat": 16.57955, "lng": 82.00610, "speed_kmh": 55},
    )
    assert b_approach.status_code == 200
    j_app = b_approach.json()
    assert j_app["approaching"] is True
    assert j_app["crash_imminent"] is True
    assert j_app["alert_level"] == "CRASH_WARNING"
    assert j_app["beep_interval_ms"] == 500

    # Flood protection: immediate rapid bursts from one device return flood_throttled=True without stalling peers
    flood_res = client.post(
        "/api/proximity/beacon",
        json={"device_id": "rider-b", "label": "Rider B", "lat": 16.57885, "lng": 82.00615, "speed_kmh": 55},
    )
    assert flood_res.status_code == 200
    assert flood_res.json()["flood_throttled"] is True

    # >5 concurrent devices (7 total) get smooth responses cleanly
    extra_ids = []
    for idx in range(1, 6):
        did = f"fleet-dev-{idx}"
        extra_ids.append(did)
        fr = client.post(
            "/api/proximity/beacon",
            json={"device_id": did, "label": f"Fleet {idx}", "lat": 16.57870 + idx * 0.0002, "lng": 82.00610, "speed_kmh": 35},
        )
        assert fr.status_code == 200
        assert fr.json()["active_count"] >= 3 + idx

    for did in ["rider-a", "rider-b", "rider-far", *extra_ids]:
        client.delete(f"/api/proximity/beacon/{did}")


def test_ela_acoustic_trilingual_and_cloudflare(client: TestClient):
    import io
    import wave
    import numpy as np

    # 1. ELA Forensics + Acoustic BulletRaja Silencer Engine
    buf = io.BytesIO()
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # Loud 140Hz + 280Hz exhaust rumble wave
    sig = (0.75 * np.sin(2 * np.pi * 140 * t) + 0.35 * np.sin(2 * np.pi * 280 * t))
    pcm = (np.clip(sig, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    buf.seek(0)

    cit_login = client.post(
        "/api/citizen/login",
        json={"username": "ela_tester", "password": "user1234", "name": "ELA Acoustic Tester", "cf_turnstile_token": "XXXX.DUMMY.TOKEN.XXXX"},
    )
    assert cit_login.status_code == 200, cit_login.text
    cit_token = cit_login.json()["access_token"]
    up = client.post(
        "/api/reports/analyze",
        headers={"Authorization": f"Bearer {cit_token}"},
        files=[
            ("files", ("bike.jpg", _make_sample_jpeg((60, 70, 90)), "image/jpeg")),
            ("audio", ("silencer.wav", buf.getvalue(), "audio/wav")),
        ],
        data={"device_lat": 15.8281, "device_lng": 78.0373},
    )
    assert up.status_code == 200, up.text
    rid = up.json()["report_id"]

    st = client.get(f"/api/reports/{rid}/status").json()
    assert st["ela"]["ela_ran"] is True
    assert st["audio_analysis"]["analyzed"] is True
    assert st["audio_analysis"]["modified_silencer_detected"] is True
    assert st["audio_analysis"]["estimated_spl_db"] >= 80.0
    assert "Silencer" in st["violation"] or "Exhaust" in st["violation"]

    note_res = client.patch(
        f"/api/reports/{rid}/note",
        headers={"Authorization": f"Bearer {cit_token}"},
        json={"note": "Modified Bullet exhaust near clock tower junction"},
    )
    assert note_res.status_code == 200
    assert "clock tower" in note_res.json()["citizen_claimed"]

    client.post(f"/api/reports/{rid}/confirm", headers={"Authorization": f"Bearer {cit_token}"})

    # 2. Trilingual Challan (EN + Telugu + Hindi)
    knl_token = _login(client, "officer_kurnool")
    app_res = client.post(
        f"/api/reports/{rid}/approve",
        headers={"Authorization": f"Bearer {knl_token}"},
        json={"plate_override": "AP21SIL99"},
    )
    assert app_res.status_code == 200, app_res.text
    ch = app_res.json()["challan"]
    assert ch["text_en"] and ch["text_te"] and ch["text_hi"]
    assert "चालान" in ch["text_hi"]

    # 3. Cloudflare Proxy Integration & Header Awareness (both Cloudflare & 192 LAN coexist cleanly)
    cf_info = client.get(
        "/api/server/info",
        headers={
            "Host": "demo-challankarta.trycloudflare.com",
            "CF-Visitor": '{"scheme":"https"}',
            "CF-Ray": "8a1234567890-MAA",
            "CF-Connecting-IP": "103.50.22.14",
        },
    )
    assert cf_info.status_code == 200
    cf_j = cf_info.json()
    assert cf_j["cloudflare_integrated"] is True
    assert cf_j["cf_active"] is True
    assert cf_j["cloudflare_url"].startswith("https://") and ".trycloudflare.com" in cf_j["cloudflare_url"]
    assert cf_j["cf_connecting_ip"] == "103.50.22.14"

    # Confirm Cloudflare page HTML request does not redirect-loop when FORCE_HTTPS=1
    import os as _os
    prev_force = _os.environ.get("CHALLANKARTA_FORCE_HTTPS")
    _os.environ["CHALLANKARTA_FORCE_HTTPS"] = "1"
    try:
        cf_page = client.get(
            "/",
            headers={"Host": "demo-challankarta.trycloudflare.com", "CF-Visitor": '{"scheme":"https"}'},
            follow_redirects=False,
        )
        assert cf_page.status_code == 200

        lan_http = client.get(
            "/",
            headers={"Host": "192.168.174.45:8000"},
            follow_redirects=False,
        )
        assert lan_http.status_code == 307
        assert lan_http.headers["location"].startswith("https://192.168.174.45:8443")
    finally:
        if prev_force is None:
            _os.environ.pop("CHALLANKARTA_FORCE_HTTPS", None)
        else:
            _os.environ["CHALLANKARTA_FORCE_HTTPS"] = prev_force

    # 4. PC IP-hint fallback + live movement trail & Set PC Exact Pin UI
    ip_hint = client.get("/api/location/ip-hint")
    assert ip_hint.status_code == 200
    assert ip_hint.json()["lat"] is not None and ip_hint.json()["lng"] is not None
    radar_html = client.get("/radar").text
    assert "Set PC Exact Pin" in radar_html and "setManualPin" in client.get("/assets/govbar.js").text
