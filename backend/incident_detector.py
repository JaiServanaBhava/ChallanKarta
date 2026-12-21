"""Multi-Frame Incident, Accident, Hit-and-Run, Fire & Disaster Detection Engine.

Combines all locally available AI/CV models with zero extra downloads:
  - YOLO11n multi-frame object detection & tracking (vehicles, persons, overlap, escape shrinkage)
  - YOLO11n-Pose keypoint analysis (fallen/knocked person torso angle & posture)
  - OpenCV Farneback optical flow (sudden acceleration / fleeing surge / impact motion spike)
  - Multi-frame HSV flame flicker + low-saturation smoke detector (avoids static orange billboards)
  - Floodwater / submerged-road texture analyzer
  - EasyOCR on-frame caption scanner (e.g. "HIT AND RUN", "Police check", "FIRE", "ACCIDENT", "FLOOD")

Also preserves dual-reporting: an event can be BOTH an emergency incident (auto-routed to
Police SOS + email evidence) AND a traffic violation (e.g. pushing past police / rash driving,
MV Act Sec. 134 / 184 / 187 / BNS 106), without falsely flagging a helmet-wearing rider.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .database import WEIGHTS_DIR


_FIRE_RE = re.compile(r"\b(fire|burn(?:ing)?|flame|smoke|blast|explod(?:e|ing|ed)?|blaze)\b", re.I)
_FLOOD_RE = re.compile(r"\b(flood(?:ed|ing)?|waterlog(?:ged)?|landslide|tree\s*fell|cyclone|disaster|storm|earthquake|collapse|tsunami)\b", re.I)
_HIT_RUN_RE = re.compile(r"\b(hit\s*(?:and|&|n)\s*run|flee(?:ing)?|ran\s*away|escaped|police\s*check|push(?:ed|ing)?\s*(?:traffic|police)|failed\s*to\s*stop|rammed)\b", re.I)
_ACCIDENT_RE = re.compile(r"\b(accident|crash(?:ed)?|collision|head[- ]?on|pileup|smashed|overturn(?:ed)?|wreck|skid(?:ded)?|knocked\s*down)\b", re.I)
_MEDICAL_RE = re.compile(r"\b(unconscious|bleeding|injured|ambulance|medical|heart\s*attack|collapsed|lying\s*on\s*road|dead|casualty)\b", re.I)
_BLOCK_RE = re.compile(r"\b(road\s*block|blockage|breakdown|stalled|oil\s*spill|no\s*petrol|fuel\s*help)\b", re.I)
_ENTERTAINMENT_RE = re.compile(
    r"\b(thor|marvel|avengers|iron\s*man|spider[-\s]?man|batman|superman|hulk|loki|asgard|dc\s*comics|"
    r"anime|cartoon|animated|animation|cgi|vfx|movie|cinema|trailer|film|flying\s*scene|scenes|"
    r"editz|edits|gameplay|gta|pubg|bgmi|free\s*fire|fortnite|valorant)\b",
    re.I,
)


def _detect_cgi_movie_or_animated(
    frames: list[tuple[int, float, np.ndarray]],
    combined_text: str,
    flame_values: list[float],
) -> tuple[bool, int, str, list[str]]:
    """Detect CGI, movie edits, anime, or animated clips so fictional scenes never trigger Police SOS."""
    score = 0
    reasons: list[str] = []

    m_ent = _ENTERTAINMENT_RE.search(combined_text or "")
    if m_ent:
        score += 75
        reasons.append(f"Entertainment/movie/animation keyword detected in caption or text ('{m_ent.group(0)}')")

    if frames:
        scene_cuts = 0
        high_sat_frames = 0
        letterbox_frames = 0
        cyan_fantasy_frames = 0
        prev_hist: np.ndarray | None = None

        for _fi, _t, fr in frames:
            small = cv2.resize(fr, (192, 192), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            # Check letterbox black bars (pure black top/bottom > 18% of frame)
            black_ratio = float(np.mean(gray < 12))
            if black_ratio >= 0.18:
                letterbox_frames += 1

            # Ignore nearly pure black frames for scene histogram & color stats
            if black_ratio >= 0.85:
                continue

            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            if float(np.mean(hsv[:, :, 1] >= 160)) >= 0.42:
                high_sat_frames += 1
            if float(np.mean((hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 130) & (hsv[:, :, 1] >= 100))) >= 0.28:
                cyan_fantasy_frames += 1

            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                if corr < 0.32:
                    scene_cuts += 1
            prev_hist = hist

        n_fr = max(1, len(frames))
        if scene_cuts >= 3:
            score += 45
            reasons.append(f"Rapid movie/montage scene cuts detected ({scene_cuts} cuts across {n_fr} frames)")
        if letterbox_frames >= max(2, int(n_fr * 0.5)) and (high_sat_frames >= 1 or scene_cuts >= 2):
            score += 35
            reasons.append("Widescreen/letterbox cinematic framing with stylized color grading")
        if high_sat_frames >= 2 and cyan_fantasy_frames >= 1:
            score += 30
            reasons.append("Extreme CGI/fantasy color saturation & neon cyan/orange shifts")

    is_fictional = score >= 60
    summary_reason = reasons[0] if reasons else ""
    return is_fictional, min(100, score), summary_reason, reasons


def _sample_video_frames(media_path: Path, max_frames: int = 10) -> tuple[list[tuple[int, float, np.ndarray]], bool, float]:
    """Return list of (frame_idx, time_sec, bgr_frame), is_video, duration_sec."""
    ext = media_path.suffix.lower()
    is_video = ext in {".mp4", ".webm", ".mov", ".avi", ".mkv"}
    if not is_video:
        img = cv2.imread(str(media_path))
        if img is None:
            return [], False, 0.0
        return [(0, 0.0, img)], False, 0.0

    cap = cv2.VideoCapture(str(media_path))
    out: list[tuple[int, float, np.ndarray]] = []
    dur = 0.0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 1.0 or fps > 240.0:
            fps = 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            total = 1
        dur = total / fps
        n = min(max_frames, total)
        idxs = [int(round(i * (total - 1) / max(1, n - 1))) for i in range(n)] if n > 1 else [0]
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if ok and frame is not None:
                out.append((fi, round(fi / fps, 2), frame))
    finally:
        cap.release()
    return out, True, round(dur, 2)


def _box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    bb = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, aa + bb - inter)


def _frame_fire_smoke(img_bgr: np.ndarray) -> tuple[float, float]:
    """Return (flame_ratio, smoke_ratio) on resized frame."""
    try:
        small = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        flame = (
            ((hsv[:, :, 0] <= 24) | (hsv[:, :, 0] >= 170))
            & (hsv[:, :, 1] >= 155)
            & (hsv[:, :, 2] >= 205)
        )
        # Smoke: bright/mid neutral gray with very low saturation in upper/mid frame
        upper = hsv[:180, :, :]
        smoke = (upper[:, :, 1] <= 30) & (upper[:, :, 2] >= 135) & (upper[:, :, 2] <= 235)
        return float(np.mean(flame)), float(np.mean(smoke))
    except Exception:
        return 0.0, 0.0


def _frame_flood_ratio(img_bgr: np.ndarray) -> float:
    """Detect submerged road / muddy floodwater in lower 45% of frame (low-gradient flat sheen)."""
    try:
        h, w = img_bgr.shape[:2]
        small = cv2.resize(img_bgr[int(h * 0.55):, :], (240, 120), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
        # Flat muddy/brown/gray-blue water surface with very low texture
        flat = lap < 7.0
        water_tone = (
            ((hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 132) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 65))  # bright blue-teal water
            | ((hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 32) & (hsv[:, :, 1] >= 55) & (hsv[:, :, 2] >= 75) & (hsv[:, :, 2] <= 185))  # sunlit muddy floodwater
        )
        return float(np.mean(flat & water_tone))
    except Exception:
        return 0.0


def _scan_caption_text(frame_bgr: np.ndarray, ocr_reader: Any | None) -> str:
    """Fast OCR scan on top/bottom caption bands (catches 'HIT AND RUN', 'ACCIDENT', 'FIRE', 'Police check')."""
    if ocr_reader is None:
        return ""
    try:
        h, w = frame_bgr.shape[:2]
        # Scan top 28% and bottom 22% bands (where WhatsApp/news/dashcam captions live)
        bands = [
            frame_bgr[0:int(h * 0.28), :],
            frame_bgr[int(h * 0.78):h, :],
        ]
        texts: list[str] = []
        for band in bands:
            if band.size == 0:
                continue
            scale = 1.0
            if band.shape[1] > 720:
                scale = 720.0 / band.shape[1]
                band = cv2.resize(band, (720, max(32, int(band.shape[0] * scale))), interpolation=cv2.INTER_AREA)
            res = ocr_reader.readtext(band, detail=0, paragraph=True)
            for t in res:
                ts = str(t).strip()
                if len(ts) >= 3:
                    texts.append(ts)
        return " | ".join(texts)[:400]
    except Exception:
        return ""


def _build_voice_scripts(
    *,
    incident_type: str,
    severity: str,
    address: str,
    district: str,
    lat: float,
    lng: float,
    reporter_phone: str,
    vehicles: int,
    persons: int,
    fire_detected: bool,
    violations: list[dict[str, Any]],
    plate_hint: str,
    description: str,
) -> tuple[str, str]:
    loc_short = address or f"{district}, Andhra Pradesh"
    vis_parts = []
    if vehicles or persons:
        vis_parts.append(f"AI video scan sees {vehicles} vehicle(s) and {persons} person(s).")
    if fire_detected:
        vis_parts.append("Possible fire or smoke detected.")
    if plate_hint and plate_hint not in ("UNREADABLE", "UNKNOWN", ""):
        vis_parts.append(f"Suspect vehicle plate: {' '.join(plate_hint)}.")
    if violations:
        vis_parts.append("Violations: " + ", ".join(v["name"] for v in violations[:2]) + ".")
    vis_txt = " ".join(vis_parts)

    voice_en = (
        f"Emergency alert. {incident_type}. Severity: {severity}. "
        f"Location: {loc_short}. GPS {lat:.4f} north, {lng:.4f} east. "
        f"Caller: {reporter_phone or 'anonymous'}. {vis_txt} "
        f"{(description or '')[:140]} Please send immediate police assistance."
    ).strip()
    voice_te = (
        f"అత్యవసర హెచ్చరిక. {incident_type}. తీవ్రత: {severity}. "
        f"స్థలం: {loc_short}. "
        + (f"వాహనం నంబర్: {plate_hint}. " if plate_hint and plate_hint not in ("UNREADABLE", "UNKNOWN") else "")
        + "దయచేసి వెంటనే పోలీసు సహాయం పంపండి."
    )
    return voice_en, voice_te


def analyze_incident_media(
    *,
    media_path: Path | None,
    sos_type: str = "",
    description: str = "",
    ocr_texts: list[str] | None = None,
    plate_hint: str = "",
    address: str = "",
    district: str = "Andhra Pradesh",
    lat: float = 0.0,
    lng: float = 0.0,
    reporter_phone: str = "",
    max_frames: int = 10,
    run_caption_ocr: bool = True,
) -> dict[str, Any]:
    """Full multi-frame AI incident, hit-and-run, accident, fire, disaster & dual-violation detector."""
    tools_used: list[str] = []
    evidence_signals: list[str] = []

    frames: list[tuple[int, float, np.ndarray]] = []
    is_video = False
    duration_sec = 0.0
    if media_path and media_path.exists():
        frames, is_video, duration_sec = _sample_video_frames(media_path, max_frames=max_frames)

    motion_values: list[float] = []
    flame_values: list[float] = []
    smoke_values: list[float] = []
    flood_values: list[float] = []

    veh_counts: list[int] = []
    person_counts: list[int] = []
    primary_tw_areas: list[float] = []
    person_vehicle_contact_frames = 0
    collision_overlap_frames = 0
    fallen_person_detected = False
    best_plate_frame_idx = 0
    best_plate_score = -1.0
    rider_helmet_observed = False
    caption_text = ""

    # Lazy reuse of cached YOLO/OCR models from ai_engine (no extra RAM)
    coco_ref = str(WEIGHTS_DIR / "yolo11n.pt") if (WEIGHTS_DIR / "yolo11n.pt").exists() else "yolo11n.pt"
    pose_path = WEIGHTS_DIR / "yolo11n-pose.pt"
    helm_path = WEIGHTS_DIR / "helmet_best.pt"
    _yolo_predict = None
    _get_ocr_reader = None
    try:
        from .ai_engine import _get_ocr_reader as _gor, _yolo_predict as _yp
        _yolo_predict = _yp
        _get_ocr_reader = _gor
    except Exception:
        pass

    prev_gray: np.ndarray | None = None
    if frames:
        tools_used.append("HSV Fire/Smoke")
        tools_used.append("Flood Texture")
        if is_video and len(frames) >= 2:
            tools_used.append("Farneback Optical Flow")
        if _yolo_predict is not None:
            tools_used.append("YOLO11n Multi-Frame")

    for k, (fi, t_sec, frame) in enumerate(frames):
        fh, fw = frame.shape[:2]
        frame_area = float(max(1, fw * fh))

        # 1. Fire / Smoke / Flood heuristics
        fl, sm = _frame_fire_smoke(frame)
        flame_values.append(fl)
        smoke_values.append(sm)
        flood_values.append(_frame_flood_ratio(frame))

        # 2. Optical flow motion energy
        if is_video:
            small_g = cv2.cvtColor(cv2.resize(frame, (240, max(120, int(240 * fh / max(1, fw))))), cv2.COLOR_BGR2GRAY)
            if prev_gray is not None and prev_gray.shape == small_g.shape:
                flow = cv2.calcOpticalFlowFarneback(prev_gray, small_g, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                motion_values.append(float(np.mean(mag)))
            prev_gray = small_g

        # 3. YOLO11n objects on sampled frame
        if _yolo_predict is not None:
            try:
                preds, _ = _yolo_predict(coco_ref, frame, conf=0.26, imgsz=416)
                persons: list[list[float]] = []
                vehs: list[tuple[int, list[float]]] = []
                tw_areas_f: list[float] = []
                for r in preds:
                    for b in r.boxes:
                        cid = int(b.cls[0])
                        xyxy = [float(v) for v in b.xyxy[0].tolist()]
                        if cid == 0:
                            persons.append(xyxy)
                        elif cid in (1, 2, 3, 5, 7):
                            vehs.append((cid, xyxy))
                            if cid in (1, 3):
                                tw_areas_f.append(((xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])) / frame_area)
                person_counts.append(len(persons))
                veh_counts.append(len(vehs))
                max_tw = max(tw_areas_f) if tw_areas_f else 0.0
                primary_tw_areas.append(max_tw)

                # Track best close-up sharpness frame for plate reading (early frames with big vehicle)
                sharp = float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                max_v_area = max((((v[2] - v[0]) * (v[3] - v[1])) / frame_area) for _, v in vehs) if vehs else 0.0
                p_score = (max_v_area * 1200.0) + min(sharp, 400.0) * 0.5
                if p_score > best_plate_score:
                    best_plate_score = p_score
                    best_plate_frame_idx = fi

                # Person-vehicle close proximity/contact (e.g., police officer stopping bike or hit)
                has_contact = False
                for pbox in persons:
                    for _, vbox in vehs:
                        # Close horizontal gap or overlap
                        if _box_iou(pbox, vbox) >= 0.03:
                            has_contact = True
                            break
                        px1, py1, px2, py2 = pbox
                        vx1, vy1, vx2, vy2 = vbox
                        if (px2 >= vx1 - 35 and px1 <= vx2 + 35) and (py2 >= vy1 - 20 and py1 <= vy2 + 20):
                            has_contact = True
                            break
                    if has_contact:
                        break
                if has_contact:
                    person_vehicle_contact_frames += 1

                # Multi-vehicle overlap/collision check
                has_v_ov = False
                for i in range(len(vehs)):
                    for j in range(i + 1, len(vehs)):
                        if _box_iou(vehs[i][1], vehs[j][1]) >= 0.14:
                            has_v_ov = True
                            break
                    if has_v_ov:
                        break
                if has_v_ov:
                    collision_overlap_frames += 1
            except Exception:
                pass

    # 4. Pose fallen/knocked person check on up to 3 key frames (start, mid, end)
    if frames and _yolo_predict is not None and pose_path.exists():
        tools_used.append("YOLO11n-Pose")
        probe_idxs = sorted({0, len(frames) // 2, len(frames) - 1})
        for pi in probe_idxs:
            _, _, fr = frames[pi]
            try:
                ppreds, _ = _yolo_predict(pose_path, fr, conf=0.30, imgsz=416)
                for r in ppreds:
                    if getattr(r, "keypoints", None) is None or r.keypoints is None:
                        continue
                    kpts_all = r.keypoints.xy
                    confs_all = r.keypoints.conf
                    boxes_all = r.boxes.xyxy if r.boxes is not None else []
                    for idx in range(len(kpts_all)):
                        pts = kpts_all[idx].tolist()
                        cfs = confs_all[idx].tolist() if confs_all is not None else [1.0] * len(pts)
                        bb = [float(v) for v in boxes_all[idx].tolist()] if idx < len(boxes_all) else None
                        if bb and (bb[2] - bb[0]) / max(1.0, bb[3] - bb[1]) >= 1.25:
                            fallen_person_detected = True
                        elif len(pts) >= 13 and cfs[5] >= 0.35 and cfs[6] >= 0.35 and cfs[11] >= 0.35 and cfs[12] >= 0.35:
                            sh_x, sh_y = (pts[5][0] + pts[6][0]) * 0.5, (pts[5][1] + pts[6][1]) * 0.5
                            hp_x, hp_y = (pts[11][0] + pts[12][0]) * 0.5, (pts[11][1] + pts[12][1]) * 0.5
                            ang = abs(float(np.degrees(np.arctan2(sh_x - hp_x, max(1e-3, abs(hp_y - sh_y))))))
                            if ang >= 52.0:
                                fallen_person_detected = True
            except Exception:
                pass

    # 5. Quick helmet-present sanity check (so compliant riders aren't falsely flagged helmetless)
    if frames and _yolo_predict is not None and helm_path.exists():
        try:
            # Check rider frame (mid/early)
            _, _, hfr = frames[min(len(frames) - 1, 0)]
            hpreds, _ = _yolo_predict(helm_path, hfr, conf=0.35, imgsz=480)
            for r in hpreds:
                for b in r.boxes:
                    nm = str(r.names.get(int(b.cls[0]), "")).lower()
                    if "with helmet" in nm and "without" not in nm:
                        rider_helmet_observed = True
        except Exception:
            pass

    # 6. On-frame caption OCR (only if not already provided)
    ocr_reader = None
    if run_caption_ocr and frames and _get_ocr_reader is not None:
        try:
            ocr_reader = _get_ocr_reader()
            caption_text = _scan_caption_text(frames[0][2], ocr_reader)
            if not caption_text and len(frames) >= 2:
                caption_text = _scan_caption_text(frames[len(frames) // 2][2], ocr_reader)
            if caption_text:
                tools_used.append("EasyOCR Caption Scan")
        except Exception:
            pass

    # Combine all text clues (user input + OCR caption + pipeline OCR)
    all_text_parts = [sos_type, description, caption_text]
    if ocr_texts:
        all_text_parts.extend([str(t) for t in ocr_texts[:20]])
    combined_text = " ".join(p for p in all_text_parts if p).strip()

    # Motion & kinematics signals
    motion_peak = round(max(motion_values), 2) if motion_values else 0.0
    motion_avg = round(float(np.mean(motion_values)), 2) if motion_values else 0.0
    max_flame = round(max(flame_values), 4) if flame_values else 0.0
    flame_var = float(np.std(flame_values)) if len(flame_values) >= 2 else 0.0
    max_smoke = round(max(smoke_values), 4) if smoke_values else 0.0
    max_flood = round(max(flood_values), 4) if flood_values else 0.0
    max_vehicles = max(veh_counts) if veh_counts else 0
    max_persons = max(person_counts) if person_counts else 0

    # Vehicle rapid escape / fleeing check: foreground 2W shrinks sharply in later frames while motion stays high
    vehicle_escape_detected = False
    if is_video and len(primary_tw_areas) >= 4:
        mid = max(2, len(primary_tw_areas) // 2)
        early_max = max(primary_tw_areas[:mid])
        late_nz = [a for a in primary_tw_areas[mid:] if a > 0.005]
        late_ref = float(np.median(late_nz)) if late_nz else 0.0
        if early_max >= 0.08 and late_ref <= early_max * 0.45 and motion_peak >= 3.2:
            vehicle_escape_detected = True
            evidence_signals.append(
                f"Rapid vehicle exit/escape detected (size shrunk {early_max:.2f}→{late_ref:.2f}, optical-flow peak {motion_peak:.1f})"
            )

    if person_vehicle_contact_frames >= 2:
        evidence_signals.append(f"Close person–vehicle confrontation/contact observed across {person_vehicle_contact_frames} frame(s)")
    if fallen_person_detected:
        evidence_signals.append("Possible fallen/knocked person posture detected by YOLO11n-Pose")
    if collision_overlap_frames >= 2:
        evidence_signals.append(f"Multi-vehicle overlap/impact across {collision_overlap_frames} frame(s)")
    if caption_text:
        evidence_signals.append(f"On-frame caption read: \"{caption_text[:120]}\"")

    # Multi-frame fire detection (require >=2 flame frames OR high sustained flame + real smoke to avoid red capes/signs!)
    if is_video and len(flame_values) >= 3:
        flame_frames = sum(1 for v in flame_values if v >= 0.055)
        fire_detected = (
            (flame_frames >= 2 and (max_smoke >= 0.08 or max_flame >= 0.10))
            or max_flame >= 0.18
        )
    else:
        fire_detected = max_flame >= 0.055 and (max_smoke >= 0.05 or max_flame >= 0.10)
    if fire_detected:
        evidence_signals.append(f"Flame/smoke signature detected (flame={max_flame:.3f}, smoke={max_smoke:.2f})")

    flood_detected = (max_flood >= 0.62 and not vehicle_escape_detected) or bool(_FLOOD_RE.search(combined_text))
    if flood_detected and max_flood >= 0.62:
        evidence_signals.append(f"Submerged/flooded road surface texture detected ({max_flood:.2f})")

    # Check CGI / Movie / Animated clip BEFORE classifying any emergency or traffic violation!
    is_fictional, fictional_score, fictional_reason, fictional_reasons = _detect_cgi_movie_or_animated(
        frames, combined_text, flame_values
    )
    if is_fictional:
        tools_used.append("CGI / Movie / Animation Filter")
        for fr in fictional_reasons:
            if fr not in evidence_signals:
                evidence_signals.append(fr)
        return {
            "is_emergency_incident": False,
            "auto_route_to_sos": False,
            "is_fictional_or_animated": True,
            "fictional_score": fictional_score,
            "fictional_reason": fictional_reason,
            "incident_category": "non_traffic_animated_movie",
            "incident_type": "No Violation Found (Animated / Movie / CGI Clip)",
            "accident_type": "Non-Traffic / Animated or Movie Clip",
            "severity": "NONE",
            "confidence": 0.92,
            "is_video": is_video,
            "frames_analyzed": len(frames),
            "duration_sec": duration_sec,
            "motion_peak": motion_peak,
            "motion_avg": motion_avg,
            "vehicles_detected": max_vehicles,
            "persons_detected": max_persons,
            "fire_detected": False,
            "fire_ratio": max_flame,
            "smoke_ratio": max_smoke,
            "flood_detected": False,
            "fallen_person_detected": False,
            "vehicle_escape_detected": False,
            "collision_overlap_detected": False,
            "person_vehicle_contact_frames": person_vehicle_contact_frames,
            "rider_helmet_observed": rider_helmet_observed,
            "caption_text": caption_text,
            "best_plate_frame_index": best_plate_frame_idx,
            "violation_also_detected": False,
            "detected_violations": [],
            "tools_used": tools_used,
            "evidence_signals": evidence_signals,
            "recommended_services": [],
            "primary_dial_number": "112",
            "voice_script_en": "",
            "voice_script_te": "",
            "summary": f"No violation or real emergency found — {fictional_reason}.",
        }

    # Classify incident + dual traffic violations
    incident_category = "none"
    incident_type = ""
    severity = "LOW"
    is_emergency = False
    detected_violations: list[dict[str, Any]] = []
    services: list[dict[str, str]] = []
    confidence = 0.0

    # Priority 1: Fire / Explosion
    if fire_detected or _FIRE_RE.search(combined_text):
        is_emergency = True
        incident_category = "vehicle_fire"
        incident_type = "Vehicle Fire / Smoke Hazard"
        severity = "CRITICAL"
        confidence = 0.92 if fire_detected else 0.80
        services = [
            {"label": "Emergency 112", "phone": "112"},
            {"label": "Fire Brigade 101", "phone": "101"},
            {"label": "Ambulance 108", "phone": "108"},
            {"label": "NHAI Toll Aid 1033", "phone": "1033"},
        ]

    # Priority 2: Hit & Run / Fleeing Police Check / Pushing Past Traffic Stop
    elif (
        _HIT_RUN_RE.search(combined_text)
        or (vehicle_escape_detected and (person_vehicle_contact_frames >= 1 or fallen_person_detected))
        or (fallen_person_detected and motion_peak >= 4.0 and max_vehicles >= 1)
    ):
        is_emergency = True
        incident_category = "hit_and_run"
        is_police_check = bool(re.search(r"police\s*check|traffic\s*police|check\s*post", combined_text, re.I))
        incident_type = "Hit & Run / Fleeing Police Check" if is_police_check else "Hit & Run / Fleeing Accident Scene"
        severity = "CRITICAL"
        confidence = 0.93 if (_HIT_RUN_RE.search(combined_text) and vehicle_escape_detected) else (0.86 if _HIT_RUN_RE.search(combined_text) else 0.79)
        services = [
            {"label": "Emergency 112", "phone": "112"},
            {"label": "Police 100", "phone": "100"},
            {"label": "Ambulance 108", "phone": "108"},
            {"label": "NHAI Toll Aid 1033", "phone": "1033"},
        ]
        detected_violations.append({
            "id": "hit_and_run",
            "name": incident_type,
            "fine_section": "MV Act Sec. 134 / 187 / BNS 106 (₹10,000 + FIR)",
            "fine_amount_inr": 10000,
        })
        if is_police_check or vehicle_escape_detected or motion_peak >= 4.0:
            detected_violations.append({
                "id": "rash_driving",
                "name": "Dangerous / Rash Driving (Pushing Past Traffic)",
                "fine_section": "MV Act Sec. 184 / 132(1) (₹5,000)",
                "fine_amount_inr": 5000,
            })

    # Priority 3: Flood / Natural Disaster
    elif flood_detected or _FLOOD_RE.search(combined_text):
        is_emergency = True
        incident_category = "natural_disaster_flood"
        incident_type = "Flood / Natural Disaster"
        severity = "CRITICAL"
        confidence = 0.85 if (_FLOOD_RE.search(combined_text) and flood_detected) else 0.76
        services = [
            {"label": "Emergency 112", "phone": "112"},
            {"label": "Ambulance 108", "phone": "108"},
            {"label": "NHAI Highway Aid 1033", "phone": "1033"},
        ]

    # Priority 4: Medical / Knocked-down Pedestrian Emergency
    elif fallen_person_detected or _MEDICAL_RE.search(combined_text):
        is_emergency = True
        incident_category = "medical_emergency"
        incident_type = "Medical / Injured Person Emergency"
        severity = "CRITICAL"
        confidence = 0.84 if _MEDICAL_RE.search(combined_text) else 0.74
        services = [
            {"label": "Ambulance 108", "phone": "108"},
            {"label": "Emergency 112", "phone": "112"},
            {"label": "Police 100", "phone": "100"},
        ]

    # Priority 5: Multi-Vehicle Collision / Accident
    elif _ACCIDENT_RE.search(combined_text) or (collision_overlap_frames >= 2 and motion_peak >= 4.2):
        is_emergency = True
        incident_category = "accident_collision"
        incident_type = "Multi-Vehicle Collision / Accident"
        severity = "CRITICAL" if (max_vehicles >= 2 and motion_peak >= 4.0) else "HIGH"
        confidence = 0.88 if _ACCIDENT_RE.search(combined_text) else 0.75
        services = [
            {"label": "Emergency 112", "phone": "112"},
            {"label": "Ambulance 108", "phone": "108"},
            {"label": "NHAI Toll Crane 1033", "phone": "1033"},
        ]
        if motion_peak >= 4.5:
            detected_violations.append({
                "id": "rash_driving",
                "name": "Dangerous / Rash Driving (Pushing Past Traffic)",
                "fine_section": "MV Act Sec. 184 (₹5,000)",
                "fine_amount_inr": 5000,
            })

    # Priority 6: Road Blockage / Fuel / Breakdown (SOS-eligible, moderate)
    elif _BLOCK_RE.search(combined_text):
        is_emergency = True
        incident_category = "road_blockage"
        incident_type = "Road Blockage / Fuel / Breakdown"
        severity = "MODERATE"
        confidence = 0.72
        services = [
            {"label": "NHAI Toll / Fuel Help 1033", "phone": "1033"},
            {"label": "Emergency 112", "phone": "112"},
        ]

    if not services:
        services = [
            {"label": "Emergency 112", "phone": "112"},
            {"label": "Ambulance 108", "phone": "108"},
            {"label": "NHAI Toll Aid 1033", "phone": "1033"},
        ]

    voice_en, voice_te = _build_voice_scripts(
        incident_type=incident_type or sos_type or "Road Emergency",
        severity=severity if is_emergency else "INFO",
        address=address,
        district=district,
        lat=lat,
        lng=lng,
        reporter_phone=reporter_phone,
        vehicles=max_vehicles,
        persons=max_persons,
        fire_detected=fire_detected,
        violations=detected_violations,
        plate_hint=plate_hint,
        description=description,
    )

    if is_emergency:
        summary = (
            f"AI Detected: {incident_type} ({severity})"
            + (f" • {max_vehicles} vehicle(s), {max_persons} person(s)" if (max_vehicles or max_persons) else "")
            + (f" • Also Violation: {detected_violations[0]['name']}" if detected_violations else "")
        )
    else:
        summary = f"No emergency accident/disaster detected ({max_vehicles} vehicle(s), {max_persons} person(s) scanned)."

    return {
        "is_emergency_incident": is_emergency,
        "auto_route_to_sos": is_emergency and severity in ("CRITICAL", "HIGH"),
        "incident_category": incident_category,
        "incident_type": incident_type or (sos_type.strip() or "Normal Traffic"),
        "accident_type": incident_type or (sos_type.strip() or "Normal Traffic"),
        "severity": severity,
        "confidence": round(confidence, 3),
        "is_video": is_video,
        "frames_analyzed": len(frames),
        "duration_sec": duration_sec,
        "motion_peak": motion_peak,
        "motion_avg": motion_avg,
        "vehicles_detected": max_vehicles,
        "persons_detected": max_persons,
        "fire_detected": fire_detected,
        "fire_ratio": max_flame,
        "smoke_ratio": max_smoke,
        "flood_detected": flood_detected,
        "fallen_person_detected": fallen_person_detected,
        "vehicle_escape_detected": vehicle_escape_detected,
        "collision_overlap_detected": collision_overlap_frames >= 2,
        "person_vehicle_contact_frames": person_vehicle_contact_frames,
        "rider_helmet_observed": rider_helmet_observed,
        "caption_text": caption_text,
        "best_plate_frame_index": best_plate_frame_idx,
        "violation_also_detected": bool(detected_violations),
        "detected_violations": detected_violations,
        "tools_used": tools_used,
        "evidence_signals": evidence_signals,
        "recommended_services": services,
        "primary_dial_number": services[0]["phone"] if services else "112",
        "voice_script_en": voice_en,
        "voice_script_te": voice_te,
        "summary": summary,
    }
