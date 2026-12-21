<div align="center">
<p align="center"><img src="icon.png" width="160" alt="ChallanKarta Logo"></p>

# 🚨 ChallanKarta — AI Civic Traffic Enforcement & V2V Road Safety Platform

**Zero-Touch Citizen Traffic Violation Reporting • 6 Autonomous AI Engines • Dual-Thread V2V Crash Radar • Live Police SOS**

<p>
 
  <a href="#-6-autonomous-ai-engines-why--how--where-used"><img src="https://img.shields.io/badge/AI_Vision-4_YOLO_.pt_Models-7c3aed?style=for-the-badge&logo=pytorch&logoColor=white" alt="4 YOLO Models"></a>
  <a href="#-system-architecture"><img src="https://img.shields.io/badge/Backend-FastAPI_%2B_Python-059669?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI"></a>
  <a href="#-how-to-run-windows--mac--linux--cloudflare"><img src="https://img.shields.io/badge/HTTPS-Cloudflare_%2B_LAN_SSL-f59e0b?style=for-the-badge&logo=cloudflare&logoColor=white" alt="Cloudflare & LAN HTTPS"></a>
  <a href="#-automated-test-verification"><img src="https://img.shields.io/badge/Pytest-9%2F9_Passed-22c55e?style=for-the-badge&logo=pytest&logoColor=white" alt="Tests Passing"></a>
  <a href="#-next-version-roadmap-v20-native-app"><img src="https://img.shields.io/badge/Next_Version-Mobile_App_v2.0-ec4899?style=for-the-badge&logo=android&logoColor=white" alt="Next Version App"></a>
</p>

<p>
  <a href="#-quick-start-in-60-seconds"><img src="https://img.shields.io/badge/🚀_Quick_Start-111827?style=for-the-badge" alt="Quick Start"></a>
  <a href="#-system-architecture"><img src="https://img.shields.io/badge/🏗️_Architecture-111827?style=for-the-badge" alt="Architecture"></a>
  <a href="#-why-challankarta-is-unique"><img src="https://img.shields.io/badge/💡_Why_Unique-111827?style=for-the-badge" alt="Why Unique"></a>
  <a href="#-6-autonomous-ai-engines-why--how--where-used"><img src="https://img.shields.io/badge/🤖_AI_Engines-111827?style=for-the-badge" alt="AI Engines"></a>
  <a href="#-3-minute-judge-walkthrough-how-to-see-everything"><img src="https://img.shields.io/badge/🎯_Judge_Demo-111827?style=for-the-badge" alt="Judge Demo"></a>
  <a href="#-next-version-roadmap-v20-native-app"><img src="https://img.shields.io/badge/📱_v2.0_App_Roadmap-111827?style=for-the-badge" alt="Next Version"></a>
</p>

</div>

---

## 🏆 Hackathon Highlights

**ChallanKarta** eliminates manual citizen complaint forms and unreliable single-model detectors by fusing **4 YOLO `.pt` computer-vision models**, **Toll-Gate Wiener Deblur ANPR OCR**, **EXIF + JPEG ELA Media Forensics**, **FFT Exhaust Acoustic Analysis**, **Dual-Thread Real-Time V2V Crash Alerts**, and **District-Scoped Officer Adjudication** into a single **zero-build PWA** that works simultaneously on **192.168.x.x LAN HTTPS** (macOS, Windows, Linux) and **public Cloudflare Quick Tunnels**.

---

## 💡 Why ChallanKarta Is Unique

| Traditional Reporting Apps | ChallanKarta Innovation | Why It Matters |
| :--- | :--- | :--- |
| Long manual forms asking vehicle type, plate, color, location | **Zero-Touch AI Form** (locked AI values, one-tap confirm + optional note *only* after analysis) | Citizens submit genuine proof in **seconds** while tampering with AI-locked fields is prevented |
| Rejects uploads when primary detector finds nothing | **Multi-Pass Guarantee (Pass 1 → Pass 2 → Pose → Extra `.pt` → Scene Rules → Pass 3 Review)** | **Zero blank/lost reports**; plate, vehicle, GPS & annotated proof are always preserved |
| Fails on motion-blurred night/speeding license plates | **Toll-Gate Wiener Motion Deblur + CLAHE + EasyOCR + RapidFuzz Indian Plate Normalization** | Recovers fast/blurred Indian plates (`AP09AB1234`) accurately |
| Accepts forwarded WhatsApp screenshots blindly | **EXIF + JPEG Error Level Analysis (ELA) + 3-Tier GPS Fusion (`<50m` Tier A → Tier D block)** | Flags screenshots, tampering hotspots, or GPS spoofing (`Authenticity < 70` → `Verify`) |
| Reactive challans only — zero live road prevention | **Dual-Thread V2V Collision Radar + Live SOS Dispatch + PetroFill & Toll Help** | Actively **warns riders within 1 km** with escalating **Crash Warning Sirens** and routes real-time accident videos to police |
| Monolingual notices & leaked officer identities | **Trilingual e-Challans (English + తెలుగు + हिन्दी) + Inspector Identity Privacy Toggle** | Citizens read notices in their regional language while officers can mask names publicly |

---

## 🏗️ System Architecture

```mermaid
flowchart TB
    subgraph Client["Citizen & Officer PWA (Tailwind + Alpine.js + Three.js + GSAP + Leaflet)"]
        UI["Capture / Upload / Live Vision / Radar / SOS / PetroFill / Vehicle Check"]
        WW["Off-Thread Web Worker (assets/v2v_worker.js) + Continuous GNSS Filter"]
    end

    subgraph Network["Zero-Config Dual Transport (run_lan.py)"]
        CF["Cloudflare Quick Tunnel (https://*.trycloudflare.com)"]
        LAN["LAN Self-Signed TLS HTTPS (:8443) + HTTP Auto-Upgrade (:8000)"]
    end

    subgraph Backend["FastAPI Async Core (backend/main.py)"]
        API["REST API + WebSocket (/ws/live-detect) + Rate Limit & JWT Auth"]
        V2V["Dual-Thread V2V Engine (backend/proximity.py): V2V-Device Thread + V2V-Loc Thread"]
        GEO["Geo Engine (backend/geo.py): 26 AP Districts + Zones + Overpass Petrol/Tolls + Police Dispatch"]
    end

    subgraph AI["Pluggable AI Pipeline (backend/ai_engine.py)"]
        P1["Pass 1: weights/helmet_best.pt"]
        P2["Pass 2: weights/yolo11n.pt + Scene Graph Rules + Red-Signal HSV"]
        POSE["Pose Pass: weights/yolo11n-pose.pt (Wrist-to-Ear Phone Detection)"]
        EXT["Extra .pt Auto-Loader + weights/plate_best.pt Deblur EasyOCR"]
        FOR["EXIF + JPEG ELA Forensics + BulletRaja FFT Silencer Acoustic Engine"]
        REM["Fallback: Remote INFERENCE_API_URL (colab_notebook.ipynb) / Demo Mode"]
    end

    DB[("SQLite + WAL + SHA-256 AI Cache\n(users, citizens, reports, challans,\ndefence_cases, sos_alerts, vip_registry, audit_log)")]

    UI -->|HTTPS / WSS| CF
    UI -->|HTTPS / WSS| LAN
    WW -->|Flood-Guarded Beacons| CF
    WW -->|Flood-Guarded Beacons| LAN
    CF --> API
    LAN --> API
    API --> V2V
    API --> GEO
    API --> AI
    AI --> P1 & P2 & POSE & EXT & FOR & REM
    API --> DB
```

---

## 🤖 6 Autonomous AI Engines: Why, How & Where Used

| # | Engine | **Why** It Exists | **How** It Works Under the Hood | **Where Used** in Codebase |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Multi-Weight `.pt` Vision & Scene Graph** | One model cannot catch helmets, red lights, phone posture, and custom offences | Runs `helmet_best.pt`, `yolo11n.pt` (vehicles, persons, phones, traffic lights + HSV red lamp check, stop signs), `yolo11n-pose.pt` (wrist-to-ear keypoint phone detection), plus *any extra `*.pt`* in `weights/` concurrently | [backend/ai_engine.py](backend/ai_engine.py) (`_local_vision_inference`, `_run_pose_phone_pass`, `_run_extra_pt_models`) & `/ws/live-detect` |
| 2 | **Toll-Gate Wiener Deblur ANPR + Fuzzy OCR** | Fast two-wheelers & low-light photos blur number plates | Crops plates via `plate_best.pt`, applies **Wiener motion deblur + CLAHE**, runs EasyOCR, and normalizes to Indian RTO regexes via RapidFuzz | [backend/ai_engine.py](backend/ai_engine.py) (`run_plate_ocr`, `_wiener_motion_deblur`), `/vehicle`, `/api/vehicle/ocr` |
| 3 | **EXIF + JPEG ELA Media Forensics** | Prevents fake edits, Photoshop splices, or old gallery screenshots | Inspects Pillow camera EXIF + GPS + timestamp + screenshot aspect heuristics **and** re-saves JPEG @ Q=90 to compute 8×8 localized Error Level Analysis hotspot variance | [backend/ai_engine.py](backend/ai_engine.py) (`extract_exif_metadata`, `run_ela_forensics`, `compute_authenticity_score`) |
| 4 | **BulletRaja Acoustic Exhaust Classifier** | Illegal modified/popping silencers cannot be seen in a photo alone | Decodes WAV/OGG/WebM clips (`soundfile`/`wave`/energy fallback), runs `numpy.fft.rfft` in `60–420 Hz`, calculates SPL dB (`>= 80 dB` MV threshold) & impulse burst factor | [backend/ai_engine.py](backend/ai_engine.py) (`analyze_silencer_audio`), wired via `POST /api/reports/analyze` |
| 5 | **VIP Sticker & Non-PII RTO Verifier** | Detects fake `MLA`, `MP`, `GOVT`, `POLICE`, `PRESS` windshield badges without leaking owner PII | OCRs bumper/windshield crops + fuzzy keyword check, cross-verifies plate against `vip_registry` DB, and serves vehicle specs (make/model/year/insurance/PUC) without PII | [backend/ai_engine.py](backend/ai_engine.py) (`detect_vip_sticker`, `verify_vip_sticker_plate`, `build_vehicle_details`), `/vehicle` |
| 6 | **Trilingual Legal Challan Generator** | Citizens need notices in local languages, even offline without paid APIs | Optional OpenAI JSON drafting (`OPENAI_API_KEY`) with full deterministic **English + తెలుగు + हिन्दी** legal templates referencing `config/violations.json` | [backend/ai_engine.py](backend/ai_engine.py) (`draft_challan_texts`), [frontend/challan.html](frontend/challan.html), [frontend/review.html](frontend/review.html) |

---

## 🛡️ Additional Core Modules (Why, How & Where Used)

| Module | **Why** | **How** | **Where Used** |
| :--- | :--- | :--- | :--- |
| **Dual-Thread V2V Collision Radar** | Prevent collisions proactively up to `1 km` away across `>5` simultaneous phones without lag | Spawns a **Device Thread (`V2V-Device-*`)** + **Location Thread (`V2V-Loc-*`)** per active device with burst flood throttling (`<= 128` devices), tracks `closing_speed_mps`, hides names when `> 1 km`, plays Web Audio multi-harmonic **Crash Sirens** (`<= 1 km` → `<= 600m` → `<= 250m` → `CRASH_WARNING`), and falls back on PC via `/api/location/ip-hint` + draggable map pin | [backend/proximity.py](backend/proximity.py), [frontend/assets/v2v_worker.js](frontend/assets/v2v_worker.js), [frontend/assets/govbar.js](frontend/assets/govbar.js), [frontend/radar.html](frontend/radar.html) |
| **Emergency Police SOS Dispatch** | Accident/disaster victims need 1-tap dispatch with proof directly to the nearest station | Captures live/uploaded video or photo + GPS, calculates nearest police station (`config/emergency_stations.json`) via Haversine distance, and pushes live alert + media into Officer Console | [frontend/sos.html](frontend/sos.html), [backend/geo.py](backend/geo.py) (`find_nearest_police_station`), [frontend/dashboard.html](frontend/dashboard.html) |
| **PetroFill & Toll-Gate Help** | Stranded riders need nearby fuel pumps, toll contacts, and emergency helplines fast | Queries OpenStreetMap Overpass around user GPS with instant AP highway fallback (`config/emergency_stations.json`), renders map markers, callable `tel:` links, and immediate guidance | [frontend/petrofill.html](frontend/petrofill.html), `GET /api/nearby/petrol-toll` |
| **District Scoping & Citizen Tiers** | Officers should only adjudicate reports in their assigned district; citizens earn higher quotas | JWT (`OFFICER` / `SUPERVISOR`) district check (`ensure_district_access`); Citizens earn `1 pt` per accepted report (`Bronze` 10 → `Silver` 100 / 20/day → `Gold` 500 → `Diamond` 1K → `Platinum` 5K unlimited) synced to IndexedDB + SQLite | [backend/auth.py](backend/auth.py), [backend/ratelimit.py](backend/ratelimit.py), [backend/main.py](backend/main.py) |

---

## 🚀 Quick Start in 60 Seconds

### Prerequisites
* Python `3.10+`
* Install dependencies:
```bash
pip install -r requirements.txt
```

### 🌐 Option A — Dual LAN HTTPS + Cloudflare Tunnel (Recommended for Live Phone Demos)
Automatically generates a LAN TLS certificate (enabling **Phone Camera + GPS** on `192.168.x.x`), auto-reclaims busy ports (`8000`/`8443`), and launches a public **Cloudflare Quick Tunnel** (`https://*.trycloudflare.com`) if `cloudflared` is installed:

* **Windows (Command Prompt / PowerShell / Double-Click):**
  ```powershell
  start_lan.bat
  # or directly:
  python run_lan.py
  ```
* **macOS & Linux:**
  ```bash
  chmod +x start_lan.sh
  ./start_lan.sh
  ```

### 💻 Option B — Standard Localhost Server (Development)
```bash
python -m uvicorn backend.main:app --reload
```
Open `http://127.0.0.1:8000`.

### ☁️ Option C — GPU Offload via Google Colab (`INFERENCE_API_URL`)
Upload [colab_notebook.ipynb](colab_notebook.ipynb) to Google Colab, expose `/analyze` via `pyngrok`, and set `INFERENCE_API_URL` before running the backend (see [DEPLOY_PORTABILITY.md](DEPLOY_PORTABILITY.md)).

---

## 🎯 3-Minute Judge Walkthrough (How to See Everything)

| Demo Step | Page / Action | Credentials / What Judges See |
| :--- | :--- | :--- |
| **1. Sign In & Rewards** | `/login` (Cloudflare Turnstile enabled) | **Citizen:** `ravi_knl` / `citizen123` (or register any new account) • **Officers:** `officer_kurnool` / `officer_vijayawada` / `supervisor_ap` / `amalapuram` — password **`traffic123`** |
| **2. Zero-Touch AI Upload** | `/dashboard` | Drop/capture photo or video + optional exhaust audio → animated 5-stage AI scan (**YOLO + Pose + Deblur OCR + EXIF/ELA + Acoustic Engine**) → locked AI-verified form → add optional post-upload note → Submit |
| **3. Live AI Vision Stream** | `/dashboard` → **Camera** → **Start Live AI Vision** | Real-time WebSocket (`/ws/live-detect`) framing detections directly over live camera feed |
| **4. Vehicle & MLA/MP Check** | `/vehicle` (Sidebar right under Sign In) | Try `AP09PA0001` (Authentic MP Pass), `AP28ML0108` (Authentic MLA Pass), `AP28XX9999` (Fake Sticker Alert), `RJ14AB1234` (Non-PII RTO Specs) or scan a blurred plate photo |
| **5. V2V Crash Radar (`<= 1 km`)** | `/radar` (tracks on every page) | Open on 2 phones OR tap **`🚗 Demo: Move Toward Crash`** — see live movement trails, **`APPROACHING ↓`** status, distant-name privacy hiding (`> 1 km`), escalating **Crash Warning Siren**, **`⏹ Stop Beep`**, and **Proximity Alert Log** |
| **6. Emergency SOS & Officer Console** | `/sos` → `/dashboard` (Officer login) | Send SOS proof + GPS → auto-dispatched to nearest station; Officer views Live SOS feed, prioritizes queue, issues **Trilingual (EN + తెలుగు + हिन्दी) Challan** on `/review`, visible publicly on `/citizen` & `/challan` |
| **7. PetroFill & Installable PWA** | `/petrofill` & Sidebar | Scans nearby petrol pumps & toll gates with clickable numbers; click **`📲 Install ChallanKarta as App`** in sidebar |

---

## 📁 Project Structure

```text
app/
├── backend/
│   ├── main.py          # FastAPI routes, WebSockets, Cloudflare proxy awareness, API endpoints
│   ├── ai_engine.py     # Multi-.pt vision, Pose phone pass, Wiener deblur OCR, EXIF/ELA, Acoustic FFT, Trilingual LLM
│   ├── proximity.py     # Dual-thread-per-device V2V engine (>5 devices, flood guard, closing speed, privacy mask)
│   ├── geo.py           # 3-tier GPS fusion, 26 AP districts, zones, Overpass Petrol/Tolls, Police SOS dispatch
│   ├── auth.py          # JWT + bcrypt authentication, DISTRICT scoping, SUPERVISOR override
│   ├── ratelimit.py     # Citizen certificate tiers (Bronze → Platinum), reputation penalties, daily limits
│   ├── database.py      # SQLite schema, WAL mode, indexes & safe migrations
│   └── seed_data.py     # Clean sample data across AP districts + VIP sticker registry
├── config/
│   ├── violations.json          # Zero-retraining violation & fine catalog
│   ├── districts.json           # All 26 Andhra Pradesh districts + coordinates
│   ├── zones.json               # Restricted / No-Parking GeoJSON polygons
│   ├── vip_stickers.json        # Official MLA/MP/GOVT/POLICE plate registry
│   └── emergency_stations.json  # Patrol stations & AP highway petrol/toll fallback directory
├── frontend/            # Responsive Glassmorphism UI (dashboard, vehicle_check, sos, petrofill, radar, login, review, citizen_lookup, challan, defence + PWA manifest/SW + assets/)
├── weights/             # helmet_best.pt, plate_best.pt, yolo11n.pt, yolo11n-pose.pt (+ auto-loads any added *.pt)
├── tests/test_api.py    # Full end-to-end automated pytest suite (9/9 passing)
├── run_lan.py           # Cross-platform LAN HTTPS + Cloudflare Tunnel launcher
├── start_lan.bat        # One-click Windows launcher
├── start_lan.sh         # One-click macOS / Linux launcher
├── colab_notebook.ipynb # Free Google Colab GPU inference server notebook
├── render.yaml          # Render deployment blueprint
└── requirements.txt     # Python dependencies
```

---

## 🧪 Automated Test Verification

```bash
python -m pytest tests/test_api.py -v
```
Verified **9/9 tests passing** covering frontend pages & PWA assets, Cloudflare Turnstile enforcement, live WebSocket AI detection, district scoping & supervisor override, citizen tiers & officer privacy toggle, 3-tier GPS fusion & VIP sticker checks, rate limits, SOS dispatch + PetroFill + multi-device V2V crash radar (`>5` devices + flood guard + name privacy), and ELA forensics + Acoustic silencer + Trilingual challans + Cloudflare headers.

---

## 📱 Next Version Roadmap (v2.0 Native App)

* **Native Android & iOS Mobile App (v2.0):** Convert the existing installable PWA into a dedicated Capacitor / React Native mobile app with always-on background GNSS foreground service & OS-level lock-screen V2V crash alerts.
* **True Deep Audio Spectrogram CNN & Visual ELA Heatmap Overlay:** Train an edge acoustic CNN for exhaust signatures and render interactive pixel-tamper ELA heatmaps on the officer review screen.
* **Automatic ANPR Multi-Frame Video Tracking:** Aggregate OCR reads across 10–15 consecutive video frames via majority vote for highway/toll-gate speeds.
* **District Authority Analytics & Automated E-Challan Sync:** Export signed PDF challans and integrate with regional traffic dispatch dashboards.

---

<div align="center">
Built by <strong>Jai Servana Bhava</strong> (<code>26B25A4614</code>) • <strong>ChallanKarta</strong>
</div>
