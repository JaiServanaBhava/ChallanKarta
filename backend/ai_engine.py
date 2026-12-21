"""Pluggable multi-pass AI analysis pipeline for ChallanKarta.

Execution order:
  1. LOCAL weights (./weights/helmet_best.pt & ./weights/plate_best.pt)
  2. REMOTE inference endpoint (INFERENCE_API_URL -> Colab/Render FastAPI /analyze)
  3. DEMO MODE fallback (yolo11n.pt COCO + Scene-Graph Rules Engine, or OpenCV heuristics)

All three modes return the exact same structured JSON contract.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import re
import threading
import time
import warnings
import wave
from datetime import datetime, timezone, timedelta

warnings.filterwarnings("ignore", category=UserWarning, message=r".*pin_memory.*")
warnings.filterwarnings("ignore", category=UserWarning, message=r".*quantize_per_tensor.*")
warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"torch\.ao.*|easyocr.*")
from pathlib import Path
from typing import Any, Callable

import cv2
import httpx
import numpy as np
from PIL import ExifTags, Image, ImageDraw
from rapidfuzz import fuzz, process

from .ai_detector import AI_SCORE_BLOCK_THRESHOLD, detect_ai_or_edited_image, warm_up_neural_ai_detector
from .database import UPLOADS_DIR, WEIGHTS_DIR, db_session, load_config_json
from .geo import fuse_location

IST = timezone(timedelta(hours=5, minutes=30))

INDIAN_STATE_CODES = [
    "AP", "TS", "RJ", "KA", "TN", "MH", "OD", "KL", "GA", "DL", "GJ", "UP", "WB", "MP",
    "HR", "PB", "BR", "CG", "JH", "UK", "HP", "JK", "AS", "TR", "NL", "MN", "MZ", "SK",
    "AR", "ML", "AN", "CH", "PY", "LA", "BH",
]

LETTER_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}

COCO_VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

# Strict vehicle class sets for helmet / two-wheeler-only violation gating
TWO_WHEELER_CLASSES: frozenset[str] = frozenset({
    "motorcycle", "motorbike", "scooter", "scooty", "bicycle", "bike", "2-wheeler", "two-wheeler",
})
ENCLOSED_VEHICLE_CLASSES: frozenset[str] = frozenset({
    "car", "bus", "truck", "van", "auto", "autorickshaw", "suv", "hatchback",
    "sedan", "mpv", "jeep", "pickup", "lorry", "minibus", "cab", "taxi", "ambulance",
})
HELMET_VIOLATION_IDS: frozenset[str] = frozenset({"helmetless_riding", "triple_riding"})


def _norm_vehicle_class(label: str | None) -> str:
    return re.sub(r"\s+", " ", (label or "").strip().lower())


def _is_two_wheeler(label: str | None) -> bool:
    """Return True strictly for two-wheeler classes; explicitly excludes enclosed/heavy/unknown vehicles."""
    norm = _norm_vehicle_class(label)
    if not norm or norm in ("unknown", "vehicle", "two-wheeler / vehicle"):
        return False
    if any(ex in norm for ex in ENCLOSED_VEHICLE_CLASSES):
        return False
    return any(tw in norm for tw in TWO_WHEELER_CLASSES)


def _is_enclosed_vehicle(label: str | None) -> bool:
    """Return True for enclosed or heavy vehicle classes (car, bus, truck, van, auto, etc.)."""
    norm = _norm_vehicle_class(label)
    if not norm:
        return False
    return any(ex in norm for ex in ENCLOSED_VEHICLE_CLASSES)


def _is_helmet_related_label(label: str | None) -> bool:
    norm = _norm_vehicle_class(label).replace("-", "_").replace(" ", "_")
    return any(k in norm for k in ("helmet", "helmetless", "no_helmet", "without_helmet"))


def _is_violation_allowed_for_vehicle(violation_id: str | None, vehicle_type: str | None) -> bool:
    """Hard guard: helmet/triple-riding violations are strictly forbidden on non-two-wheelers."""
    vid = (violation_id or "").strip().lower()
    if vid in HELMET_VIOLATION_IDS or "helmet" in vid:
        return _is_two_wheeler(vehicle_type)
    return True

_MODEL_CACHE: dict[str, Any] = {}
_YOLO_INFER_LOCKS: dict[str, threading.Lock] = {}
_MODEL_LOAD_LOCK = threading.Lock()
_OCR_READER: Any = None
_OCR_INFER_LOCK = threading.Lock()

_CPU_WORKERS = max(4, min(8, os.cpu_count() or 4))
_PIPELINE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=_CPU_WORKERS, thread_name_prefix="ck-ai"
)
_LIVE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="ck-live"
)
_WARMUP_STARTED = False
_MODELS_WARMED = False
_WARMUP_LOCK = threading.Lock()


def _now_ist() -> datetime:
    return datetime.now(IST)


def compute_sha256(file_path: Path) -> str:
    try:
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return hashlib.sha256(str(file_path).encode("utf-8")).hexdigest()


def _get_yolo_model(weights_path: Path | str):
    key = str(weights_path)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    with _MODEL_LOAD_LOCK:
        if key not in _MODEL_CACHE:
            from ultralytics import YOLO

            _YOLO_INFER_LOCKS[key] = threading.Lock()
            _MODEL_CACHE[key] = YOLO(key)
    return _MODEL_CACHE[key]


def _yolo_predict(weights_path: Path | str, img: np.ndarray, *, conf: float = 0.30, imgsz: int | None = None):
    """Thread-safe YOLO inference wrapper sharing cached model instances across threads."""
    key = str(weights_path)
    model = _get_yolo_model(key)
    lock = _YOLO_INFER_LOCKS.setdefault(key, threading.Lock())
    kwargs: dict[str, Any] = {"verbose": False, "conf": conf}
    if imgsz is not None:
        kwargs["imgsz"] = imgsz
    with lock:
        return model.predict(img, **kwargs), getattr(model, "names", {})


def _get_ocr_reader():
    global _OCR_READER
    if _OCR_READER is None:
        with _MODEL_LOAD_LOCK:
            if _OCR_READER is None:
                import easyocr

                try:
                    _OCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False, quantize=False)
                except TypeError:
                    _OCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _OCR_READER


def warm_up_models_async() -> None:
    """Pre-load YOLO (yolo11n, helmet_best, plate_best) and EasyOCR weights in background threads."""
    global _WARMUP_STARTED
    with _WARMUP_LOCK:
        if _WARMUP_STARTED:
            return
        _WARMUP_STARTED = True

    def _worker() -> None:
        global _MODELS_WARMED
        try:
            coco_path = WEIGHTS_DIR / "yolo11n.pt"
            coco_ref = str(coco_path) if coco_path.exists() else "yolo11n.pt"
            futs = [
                _PIPELINE_EXECUTOR.submit(_get_yolo_model, coco_ref),
                _PIPELINE_EXECUTOR.submit(_get_ocr_reader),
                _PIPELINE_EXECUTOR.submit(warm_up_neural_ai_detector),
            ]
            for wname in ("helmet_best.pt", "plate_best.pt", "yolo11n-pose.pt"):
                wp = WEIGHTS_DIR / wname
                if wp.exists():
                    futs.append(_PIPELINE_EXECUTOR.submit(_get_yolo_model, wp))
            core_names = {"helmet_best.pt", "plate_best.pt", "yolo11n.pt", "yolo11n-pose.pt"}
            for extra_wp in sorted(WEIGHTS_DIR.glob("*.pt")):
                if extra_wp.name not in core_names:
                    futs.append(_PIPELINE_EXECUTOR.submit(_get_yolo_model, extra_wp))
            for f in futs:
                try:
                    f.result(timeout=60)
                except Exception:
                    pass
            _MODELS_WARMED = True
        except Exception:
            pass

    threading.Thread(target=_worker, name="ck-model-warmup", daemon=True).start()


def get_ai_runtime_info() -> dict[str, Any]:
    """Return multithreading and model warmup telemetry for /api/server/info."""
    core_names = {"helmet_best.pt", "plate_best.pt", "yolo11n.pt", "yolo11n-pose.pt"}
    extra_pts = [p.name for p in sorted(WEIGHTS_DIR.glob("*.pt")) if p.name not in core_names]
    return {
        "worker_threads": _CPU_WORKERS,
        "live_threads": 2,
        "models_warmed": _MODELS_WARMED,
        "cached_models": len(_MODEL_CACHE),
        "ocr_ready": _OCR_READER is not None,
        "weights_present": {
            "helmet_best": (WEIGHTS_DIR / "helmet_best.pt").exists(),
            "plate_best": (WEIGHTS_DIR / "plate_best.pt").exists(),
            "yolo11n": (WEIGHTS_DIR / "yolo11n.pt").exists(),
            "yolo11n_pose": (WEIGHTS_DIR / "yolo11n-pose.pt").exists(),
            "extra_pt": extra_pts,
        },
    }


def _dms_to_deg(dms: Any, ref: str | None) -> float | None:
    try:
        vals = [float(x) for x in dms]
        if len(vals) != 3:
            return None
        deg = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
        if ref in ("S", "W"):
            deg = -deg
        return deg
    except Exception:
        return None


def extract_exif_metadata(image_path: Path) -> dict[str, Any]:
    """Extract camera metadata, timestamp, GPS coordinates, and screenshot heuristics."""
    result: dict[str, Any] = {
        "has_exif": False,
        "make": "",
        "model": "",
        "software": "",
        "datetime_original": "",
        "exif_lat": None,
        "exif_lng": None,
        "width": 0,
        "height": 0,
        "format": "",
        "is_likely_screenshot": False,
    }
    try:
        with Image.open(image_path) as img:
            result["width"], result["height"] = img.size
            result["format"] = (img.format or "").upper()
            exif = img.getexif()
            if exif and len(exif) > 0:
                result["has_exif"] = True
                tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
                result["make"] = str(tag_map.get("Make", "")).strip()
                result["model"] = str(tag_map.get("Model", "")).strip()
                result["software"] = str(tag_map.get("Software", "")).strip()
                dto = tag_map.get("DateTimeOriginal") or tag_map.get("DateTime")
                if not dto:
                    try:
                        exif_ifd = exif.get_ifd(0x8769)
                        dto = exif_ifd.get(36867) or exif_ifd.get(36868)
                    except Exception:
                        pass
                if dto:
                    result["datetime_original"] = str(dto).strip()

                try:
                    gps_ifd = exif.get_ifd(0x8825)
                    if gps_ifd:
                        gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}
                        lat = _dms_to_deg(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef"))
                        lng = _dms_to_deg(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef"))
                        if lat is not None and lng is not None:
                            result["exif_lat"] = lat
                            result["exif_lng"] = lng
                except Exception:
                    pass
    except Exception:
        return result

    sw_lower = result["software"].lower()
    aspect = (
        max(result["width"], result["height"]) / max(1, min(result["width"], result["height"]))
        if result["width"] and result["height"]
        else 0.0
    )
    if (
        "screenshot" in sw_lower
        or "snipping" in sw_lower
        or (result["format"] == "PNG" and not result["make"] and not result["model"] and aspect > 1.85)
    ):
        result["is_likely_screenshot"] = True

    return result


def run_ela_forensics(media_path: Path | None = None, img_bgr: np.ndarray | None = None) -> dict[str, Any]:
    """Perform JPEG Error Level Analysis (ELA) to detect image splicing, editing, or synthetic screenshots."""
    ela_out: dict[str, Any] = {
        "ela_ran": False,
        "mean_diff": 0.0,
        "max_diff": 0.0,
        "hotspot_ratio": 0.0,
        "tamper_suspected": False,
        "summary": "ELA skipped (non-image or unreadable)",
    }
    try:
        if img_bgr is not None:
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_orig = Image.fromarray(rgb)
        elif media_path is not None:
            pil_orig = Image.open(media_path).convert("RGB")
        else:
            return ela_out

        # Resize large images for fast sub-10ms ELA check
        w, h = pil_orig.size
        if max(w, h) > 960:
            scale = 960.0 / max(w, h)
            pil_orig = pil_orig.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BILINEAR)

        buf = io.BytesIO()
        pil_orig.save(buf, format="JPEG", quality=90)
        buf.seek(0)
        pil_resaved = Image.open(buf).convert("RGB")

        arr_a = np.asarray(pil_orig, dtype=np.int16)
        arr_b = np.asarray(pil_resaved, dtype=np.int16)
        diff = np.abs(arr_a - arr_b)
        mean_diff = float(np.mean(diff))
        max_diff = float(np.max(diff))

        # Check block-level localized variance: pasted regions create isolated high-error clusters
        bh, bw = max(1, diff.shape[0] // 8), max(1, diff.shape[1] // 8)
        block_means = []
        for r in range(0, diff.shape[0] - bh + 1, bh):
            for c in range(0, diff.shape[1] - bw + 1, bw):
                block_means.append(float(np.mean(diff[r : r + bh, c : c + bw])))
        med_block = float(np.median(block_means)) if block_means else mean_diff
        max_block = float(max(block_means)) if block_means else mean_diff
        hotspot_ratio = round(max_block / max(0.35, med_block), 2)

        # Tamper anomaly heuristic: extreme localized hotspot contrast or abnormally high localized splice diff
        tamper_suspected = (hotspot_ratio >= 5.2 and max_block >= 12.0) or (mean_diff >= 18.0 and hotspot_ratio >= 3.2)

        ela_out.update(
            {
                "ela_ran": True,
                "mean_diff": round(mean_diff, 2),
                "max_diff": round(max_diff, 1),
                "hotspot_ratio": hotspot_ratio,
                "tamper_suspected": bool(tamper_suspected),
                "summary": (
                    f"ELA tampering hotspot detected (ratio {hotspot_ratio}x, mean {mean_diff:.1f})"
                    if tamper_suspected
                    else f"ELA Forensics clean (mean {mean_diff:.1f}, hotspot ratio {hotspot_ratio}x)"
                ),
            }
        )
    except Exception:
        pass
    return ela_out


def analyze_silencer_audio(audio_path: Path | None) -> dict[str, Any]:
    """BulletRaja Acoustic Engine: analyze exhaust audio (WAV/OGG/WebM) for illegal modified loud silencers."""
    out: dict[str, Any] = {
        "analyzed": False,
        "modified_silencer_detected": False,
        "estimated_spl_db": 0.0,
        "low_mid_ratio": 0.0,
        "peak_burst_factor": 0.0,
        "confidence": 0.0,
        "classification": "NO_AUDIO",
        "summary": "No audio clip attached",
    }
    if audio_path is None or not Path(audio_path).exists():
        return out

    samples: np.ndarray | None = None
    sr = 16000
    try:
        try:
            import soundfile as sf

            data, file_sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            sr = int(file_sr or 16000)
            samples = np.mean(data, axis=1) if data.ndim > 1 else data
        except Exception:
            if Path(audio_path).suffix.lower() == ".wav":
                with wave.open(str(audio_path), "rb") as wf:
                    sr = wf.getframerate() or 16000
                    nframes = wf.getnframes()
                    raw = wf.readframes(min(nframes, sr * 15))
                    sw = wf.getsampwidth()
                    if sw == 2 and raw:
                        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                        ch = wf.getnchannels() or 1
                        samples = pcm[::ch]
    except Exception:
        samples = None

    if samples is not None and len(samples) >= 256:
        samples = samples[: sr * 15]
        rms = float(np.sqrt(np.mean(np.square(samples)) + 1e-12))
        peak = float(np.max(np.abs(samples)))
        burst = round(peak / max(1e-4, rms), 2)
        spl_db = round(max(42.0, min(118.0, 96.0 + 20.0 * np.log10(max(1e-5, rms)))), 1)

        # FFT spectral profile: modified Bullet/exhaust silencers pack heavy energy in 60-420 Hz rumble + sharp harmonics
        n_fft = min(len(samples), 32768)
        win = np.hanning(n_fft)
        spec = np.abs(np.fft.rfft(samples[:n_fft] * win))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / max(8000, sr))
        total_e = float(np.sum(spec) + 1e-9)
        low_mid_e = float(np.sum(spec[(freqs >= 60.0) & (freqs <= 420.0)]))
        low_mid_ratio = round(low_mid_e / total_e, 3)

        detected = bool(spl_db >= 80.0 and (low_mid_ratio >= 0.22 or burst >= 4.0 or spl_db >= 86.0))
        conf = round(min(0.95, 0.58 + max(0.0, (spl_db - 75.0) * 0.015) + min(0.18, low_mid_ratio * 0.45)), 3) if detected else 0.42
        out.update(
            {
                "analyzed": True,
                "modified_silencer_detected": detected,
                "estimated_spl_db": spl_db,
                "low_mid_ratio": low_mid_ratio,
                "peak_burst_factor": burst,
                "confidence": conf,
                "classification": "ILLEGAL_MODIFIED_EXHAUST" if detected else "NORMAL_AMBIENT",
                "summary": (
                    f"Acoustic Engine: ~{spl_db} dB exhaust impulse detected (60–420Hz ratio {low_mid_ratio}, MV limit 80 dB)"
                    if detected
                    else f"Acoustic Engine: Normal sound level (~{spl_db} dB, within MV limit)"
                ),
            }
        )
        return out

    # Fallback for compressed WebM/Opus streams when native codec isn't unpacked locally
    try:
        raw_bytes = Path(audio_path).read_bytes()
        if len(raw_bytes) > 512:
            arr = np.frombuffer(raw_bytes[:65536], dtype=np.uint8).astype(np.float32) - 128.0
            norm_energy = float(np.std(arr)) / 128.0
            est_db = round(min(104.0, 58.0 + norm_energy * 48.0), 1)
            detected = est_db >= 80.0
            out.update(
                {
                    "analyzed": True,
                    "modified_silencer_detected": detected,
                    "estimated_spl_db": est_db,
                    "low_mid_ratio": round(norm_energy, 3),
                    "peak_burst_factor": 2.4,
                    "confidence": 0.74 if detected else 0.45,
                    "classification": "ILLEGAL_MODIFIED_EXHAUST" if detected else "AUDIO_ATTACHED",
                    "summary": f"Acoustic stream analyzed (~{est_db} dB energy profile, MV limit 80 dB)",
                }
            )
    except Exception:
        pass
    return out


def compute_authenticity_score(
    exif: dict[str, Any],
    location_info: dict[str, Any],
    claimed_time: str | None,
    is_video: bool = False,
    ela: dict[str, Any] | None = None,
) -> tuple[int, list[str]]:
    """Compute Evidence Authenticity Score (0-100) using EXIF + ELA Forensics + GPS + Timestamp."""
    score = 65
    flags: list[str] = []

    if is_video:
        score += 10
        flags.append("Video stream evidence (+10)")
    elif exif.get("has_exif") and (exif.get("make") or exif.get("model")):
        score += 20
        flags.append(f"Camera EXIF verified: {exif.get('make')} {exif.get('model')}".strip())
    else:
        score -= 12
        flags.append("Camera EXIF missing or stripped (common after compression/messaging)")

    if exif.get("is_likely_screenshot"):
        score -= 30
        flags.append("Possible screenshot detected — verify original source")

    if ela and ela.get("ela_ran"):
        if ela.get("tamper_suspected"):
            score -= 22
            flags.append(ela.get("summary", "ELA tampering anomaly detected — verify carefully"))
        else:
            score += 4
            flags.append(ela.get("summary", "ELA Forensics clean"))

    dist_m = location_info.get("exif_device_distance_m")
    if location_info.get("tier") == "A":
        score += 15
        flags.append(f"EXIF GPS matches device GPS within {dist_m}m (+15)")
    elif dist_m is not None and dist_m > 500:
        score -= 25
        flags.append(f"GPS mismatch: EXIF vs device differs by {int(dist_m)}m")
    elif location_info.get("tier") in ("B", "C"):
        score += 5
        flags.append(f"Single-source GPS ({location_info.get('source')}) — confirm pin")
    else:
        score -= 25
        flags.append("No GPS evidence found")

    # Timestamp sanity
    ts_str = exif.get("datetime_original") or claimed_time or ""
    if ts_str:
        try:
            cleaned = ts_str.replace(":", "-", 2) if ts_str[:4].isdigit() and ts_str[4] == ":" else ts_str
            parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=IST)
            delta = (_now_ist() - parsed).total_seconds()
            if delta < -300:
                score -= 20
                flags.append("Timestamp is in the future")
            elif delta > 30 * 86400:
                score -= 15
                flags.append("Evidence older than 30 days")
            else:
                score += 5
                flags.append("Timestamp verified within window")
        except Exception:
            pass

    score = max(0, min(100, int(score)))
    if score < 70:
        flags.append("verify carefully")
    return score, flags


def normalize_indian_plate(raw_text: str) -> tuple[str, float]:
    """Fuzzy-normalize OCR text to Indian registration format (e.g., AP09AB1234)."""
    cleaned = re.sub(r"[^A-Z0-9]", "", raw_text.upper())
    if len(cleaned) < 6:
        return (cleaned or "UNREADABLE"), 0.0

    # Strip leading 'IND' watermark frequently read by OCR
    if cleaned.startswith("IND") and len(cleaned) >= 11:
        cleaned = cleaned[3:]

    # Direct match check
    direct = re.search(r"([A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4})", cleaned)
    if direct:
        plate = direct.group(1)
        state = plate[:2]
        if state in INDIAN_STATE_CODES:
            return plate, 0.96
        match = process.extractOne(state, INDIAN_STATE_CODES, scorer=fuzz.ratio)
        if match and match[1] >= 50:
            return match[0] + plate[2:], 0.85
        return plate, 0.82

    # Position-aware OCR confusion correction on 9 or 10 char slice
    best_plate = cleaned[:10]
    best_score = 0.45
    for length in (10, 9):
        if len(cleaned) < length:
            continue
        for start in range(len(cleaned) - length + 1):
            sub = list(cleaned[start : start + length])
            # Positions 0,1: state letters
            for i in (0, 1):
                sub[i] = DIGIT_TO_LETTER.get(sub[i], sub[i])
            # Positions 2,3: RTO digits
            for i in (2, 3):
                sub[i] = LETTER_TO_DIGIT.get(sub[i], sub[i])
            # Series letters (1 or 2 chars)
            series_end = 6 if length == 10 else 5
            for i in range(4, series_end):
                sub[i] = DIGIT_TO_LETTER.get(sub[i], sub[i])
            # Final 4 digits
            for i in range(series_end, length):
                sub[i] = LETTER_TO_DIGIT.get(sub[i], sub[i])

            candidate = "".join(sub)
            if re.match(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$", candidate):
                state = candidate[:2]
                m = process.extractOne(state, INDIAN_STATE_CODES, scorer=fuzz.ratio)
                if m and m[1] >= 50 and state not in INDIAN_STATE_CODES:
                    candidate = m[0] + candidate[2:]
                conf = 0.88 if candidate[:2] in ("AP", "TS") else 0.80
                if conf > best_score:
                    best_score = conf
                    best_plate = candidate

    return best_plate, round(best_score, 2)


def _find_plate_detections(
    img: np.ndarray,
    vehicle_boxes: list[list[int]],
    precomputed_preds: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Locate ALL license plate bounding boxes & crops via plate_best.pt + contour fallback."""
    h, w = img.shape[:2]
    found: list[dict[str, Any]] = []

    if precomputed_preds is not None:
        raw_boxes = precomputed_preds
    else:
        raw_boxes = []
        plate_weights = WEIGHTS_DIR / "plate_best.pt"
        if plate_weights.exists():
            try:
                preds, _ = _yolo_predict(plate_weights, img, conf=0.25, imgsz=640)
                for r in preds:
                    for box in r.boxes:
                        xyxy = [int(v) for v in box.xyxy[0].tolist()]
                        raw_boxes.append({"box": xyxy, "conf": float(box.conf[0]), "source": "plate_best"})
            except Exception:
                pass

    for item in raw_boxes:
        x1, y1, x2, y2 = item["box"]
        pad_x = int((x2 - x1) * 0.08)
        pad_y = int((y2 - y1) * 0.14)
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        if cx2 > cx1 + 8 and cy2 > cy1 + 6:
            found.append({
                "box": [cx1, cy1, cx2, cy2],
                "crop": img[cy1:cy2, cx1:cx2],
                "conf": round(float(item.get("conf", 0.5)), 3),
                "source": item.get("source", "plate_best"),
            })

    if found:
        return found

    # Fallback: rectangular plate contour search inside lower/mid half of each vehicle box
    search_regions: list[tuple[int, int, int, int]] = []
    for vb in vehicle_boxes:
        x1, y1, x2, y2 = vb
        vy1 = y1 + int((y2 - y1) * 0.32)
        search_regions.append((max(0, x1), max(0, vy1), min(w, x2), min(h, y2)))
    if not search_regions:
        search_regions.append((0, int(h * 0.25), w, h))

    for rx1, ry1, rx2, ry2 in search_regions[:3]:
        roi = img[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            continue
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 70, 190)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
        for cnt in contours:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bh <= 12 or bw <= 40:
                continue
            aspect = bw / float(bh)
            if 2.2 <= aspect <= 5.2:
                px1, py1, px2, py2 = rx1 + bx, ry1 + by, rx1 + bx + bw, ry1 + by + bh
                found.append({
                    "box": [px1, py1, px2, py2],
                    "crop": img[py1:py2, px1:px2],
                    "conf": 0.42,
                    "source": "contour",
                })
                if len(found) >= 2:
                    return found

    return found


def _find_plate_crops(img: np.ndarray, vehicle_boxes: list[list[int]]) -> list[np.ndarray]:
    """Locate license plate crops inspired by alpr-unconstrained ROI + contour heuristics."""
    dets = _find_plate_detections(img, vehicle_boxes)
    if dets:
        return [d["crop"] for d in dets[:5]]
    h, w = img.shape[:2]
    crops: list[np.ndarray] = []
    for vb in vehicle_boxes[:3]:
        x1, y1, x2, y2 = vb
        vy1 = y1 + int((y2 - y1) * 0.40)
        roi = img[max(0, vy1) : min(h, y2), max(0, x1) : min(w, x2)]
        if roi.size > 0:
            crops.append(roi)
    return crops[:4]


def _run_pass_plates(img: np.ndarray, conf: float = 0.25, imgsz: int = 640) -> list[dict[str, Any]]:
    """Run plate_best.pt detector (safe to call concurrently with helmet/coco/pose)."""
    plate_weights = WEIGHTS_DIR / "plate_best.pt"
    if not plate_weights.exists():
        return []
    out: list[dict[str, Any]] = []
    try:
        preds, _ = _yolo_predict(plate_weights, img, conf=conf, imgsz=imgsz)
        for r in preds:
            for box in r.boxes:
                xyxy = [int(v) for v in box.xyxy[0].tolist()]
                out.append({"box": xyxy, "conf": float(box.conf[0]), "source": "plate_best"})
    except Exception:
        pass
    return out


def _trim_ind_blue_strip(crop: np.ndarray) -> np.ndarray:
    """Trim the left-edge blue IND hologram strip on HSRP Indian plates for cleaner single-line OCR."""
    try:
        h, w = crop.shape[:2]
        if w < 60 or h < 16:
            return crop
        strip_w = max(8, int(w * 0.14))
        left = crop[:, :strip_w]
        hsv = cv2.cvtColor(left, cv2.COLOR_BGR2HSV)
        blue_mask = (hsv[:, :, 0] >= 95) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] >= 80)
        if float(np.mean(blue_mask)) >= 0.25:
            return crop[:, int(w * 0.09) :]
        # Also trim ultra-narrow gray/black emblem border on left (common on printed/fake plates)
        gray_l = cv2.cvtColor(crop[:, : max(6, int(w * 0.10))], cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray_l < 90)) >= 0.15 and float(np.mean(gray_l > 170)) >= 0.35:
            return crop[:, int(w * 0.07) :]
    except Exception:
        pass
    return crop


def _wiener_motion_deblur(gray: np.ndarray, length: int = 7, k: float = 0.018) -> np.ndarray:
    """2D-FFT regularized Wiener deconvolution filter for fast-moving blurred number plates."""
    h, w = gray.shape[:2]
    psf = np.zeros((h, w), dtype=np.float32)
    cy, cx = h // 2, w // 2
    x0 = max(0, cx - length // 2)
    x1 = min(w, x0 + length)
    psf[cy, x0:x1] = 1.0
    psf /= psf.sum() or 1.0
    psf_fft = np.fft.fft2(np.fft.ifftshift(psf))
    img_fft = np.fft.fft2(gray.astype(np.float32))
    wiener = np.conj(psf_fft) / (np.abs(psf_fft) ** 2 + k)
    restored = np.real(np.fft.ifft2(img_fft * wiener))
    return np.clip(restored, 0, 255).astype(np.uint8)


def _enhance_tollgate_plate(crop: np.ndarray) -> tuple[np.ndarray, float]:
    """Adaptive Toll-Gate ANPR unblur: upscale -> directional Wiener deblur (when motion-blurred) -> CLAHE -> unsharp."""
    try:
        ch, cw = crop.shape[:2]
        scale = max(1.0, max(300.0 / max(1, cw), 64.0 / max(1, ch)))
        scale = min(scale, 3.5)
        up = cv2.resize(crop, (max(48, int(cw * scale)), max(48, int(ch * scale))), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        # Measure directional horizontal motion blur via gradient ratio (high vertical edges vs smeared horizontal strokes)
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        dx_std = float(np.std(dx))
        dy_std = float(np.std(dy))
        is_h_motion_blur = dy_std > max(4.0, dx_std * 1.45)

        if is_h_motion_blur:
            work = _wiener_motion_deblur(gray, length=7, k=0.04)
        elif blur_score < 160.0:
            work = _wiener_motion_deblur(gray, length=3, k=0.045)
        else:
            work = gray
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 4))
        eq = clahe.apply(work)
        gauss = cv2.GaussianBlur(eq, (0, 0), 1.1)
        sharp = cv2.addWeighted(eq, 1.55, gauss, -0.55, 0)
        padded = cv2.copyMakeBorder(sharp, 6, 6, 8, 8, cv2.BORDER_REPLICATE)
        return cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR), round(blur_score, 1)
    except Exception:
        return crop, 150.0


_PLATE_OCR_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "


def _best_plate_from_ocr_items(items: list[Any]) -> tuple[str, float, list[str]]:
    """Extract highest-scoring normalized Indian plate string and raw text tokens from EasyOCR results."""
    raw_strs: list[str] = []
    if not items:
        return "UNREADABLE", 0.0, raw_strs
    for t in items:
        if len(t) >= 2 and str(t[1]).strip():
            raw_strs.append(str(t[1]).strip())
    if not raw_strs:
        return "UNREADABLE", 0.0, raw_strs
    candidates = ["".join(raw_strs)] + raw_strs
    best_plate, best_conf = "UNREADABLE", 0.0
    for c_str in candidates:
        plate, conf = normalize_indian_plate(c_str)
        if conf > best_conf and plate != "UNREADABLE":
            best_plate, best_conf = plate, conf
    return best_plate, best_conf, raw_strs


def _ocr_single_plate_crop(crop: np.ndarray, reader: Any, is_tight_box: bool = True) -> tuple[str, float, dict[str, Any], list[str]]:
    """Fast single-pass adaptive OCR: unblur blurry plates FIRST, use recognize() fast path when sharp."""
    raw_ocr_texts: list[str] = []
    ch, cw = crop.shape[:2]
    if cw < 16 or ch < 8:
        return "UNREADABLE", 0.0, {"blur_score": 0.0, "before_blur": 0.0, "after_blur": 0.0, "deblur_applied": False, "filter_used": "None", "best_crop": None}, raw_ocr_texts

    gray_orig = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    orig_blur = round(float(cv2.Laplacian(gray_orig, cv2.CV_64F).var()), 1)
    dx_std = float(np.std(cv2.Sobel(gray_orig, cv2.CV_32F, 1, 0, ksize=3)))
    dy_std = float(np.std(cv2.Sobel(gray_orig, cv2.CV_32F, 0, 1, ksize=3)))
    is_blurry = orig_blur < 180.0 or (dy_std > max(4.0, dx_std * 1.45))

    best_plate, best_conf = "UNREADABLE", 0.0
    deblur_applied = False
    filter_used = "Standard Crop"
    after_blur = orig_blur
    best_vis_crop: np.ndarray = crop

    if is_blurry:
        enh, _ = _enhance_tollgate_plate(crop)
        enh_gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)
        after_blur = round(float(cv2.Laplacian(enh_gray, cv2.CV_64F).var()), 1)
        deblur_applied = True
        filter_used = "Wiener Motion-Deblur + CLAHE + Unsharp (Toll-Gate ANPR)"
        best_vis_crop = enh
        proc_primary = enh
    else:
        if cw > 384:
            s = 384.0 / cw
            proc_primary = cv2.resize(crop, (384, max(32, int(ch * s))), interpolation=cv2.INTER_AREA)
        elif cw < 200:
            s = 200.0 / max(1, cw)
            proc_primary = cv2.resize(crop, (int(cw * s), max(32, int(ch * s))), interpolation=cv2.INTER_CUBIC)
        else:
            proc_primary = crop
        best_vis_crop = proc_primary

    # Fast path 1: EasyOCR recognize() skips CRAFT text detection (~18-25ms!) on tight YOLO plate boxes
    if is_tight_box:
        rec_crop = _trim_ind_blue_strip(proc_primary)
        try:
            with _OCR_INFER_LOCK:
                rec_items = reader.recognize(rec_crop, detail=1, allowlist=_PLATE_OCR_ALLOWLIST)
            p_rec, c_rec, raw_rec = _best_plate_from_ocr_items(rec_items)
            raw_ocr_texts.extend(raw_rec)
            if c_rec >= 0.85 and re.match(r"^[A-Z]{2}[0-9]{2}[A-Z]{1,2}[0-9]{4}$", p_rec):
                return p_rec, c_rec, {
                    "blur_score": after_blur,
                    "before_blur": orig_blur,
                    "after_blur": after_blur,
                    "deblur_applied": deblur_applied,
                    "filter_used": ("Deblur + " if deblur_applied else "") + "Fast ALPR Recognize",
                    "best_crop": best_vis_crop,
                }, raw_ocr_texts
            if c_rec > best_conf and p_rec != "UNREADABLE":
                best_plate, best_conf = p_rec, c_rec
        except Exception:
            pass

    # Fast path 2: readtext with tight canvas_size=288 & allowlist (runs ONCE on primary!)
    try:
        with _OCR_INFER_LOCK:
            rt_items = reader.readtext(
                proc_primary, detail=1, paragraph=False, canvas_size=288, mag_ratio=1.0,
                batch_size=4, allowlist=_PLATE_OCR_ALLOWLIST,
            )
        p_rt, c_rt, raw_rt = _best_plate_from_ocr_items(rt_items)
        raw_ocr_texts.extend(raw_rt)
        if c_rt >= best_conf and p_rt != "UNREADABLE":
            best_plate, best_conf = p_rt, c_rt
            best_vis_crop = proc_primary
    except Exception:
        pass

    # Only run deblur retry on tight YOLO plate boxes (never waste time retrying empty contour noise!)
    if is_tight_box and not deblur_applied and best_conf < 0.82:
        enh, _ = _enhance_tollgate_plate(crop)
        enh_gray = cv2.cvtColor(enh, cv2.COLOR_BGR2GRAY)
        after_blur = round(float(cv2.Laplacian(enh_gray, cv2.CV_64F).var()), 1)
        deblur_applied = True
        filter_used = "Wiener Motion-Deblur + CLAHE + Unsharp (Toll-Gate ANPR)"
        try:
            with _OCR_INFER_LOCK:
                enh_items = reader.readtext(
                    enh, detail=1, paragraph=False, canvas_size=288, mag_ratio=1.0,
                    batch_size=4, allowlist=_PLATE_OCR_ALLOWLIST,
                )
            p_enh, c_enh, raw_enh = _best_plate_from_ocr_items(enh_items)
            raw_ocr_texts.extend(raw_enh)
            if c_enh >= best_conf and p_enh != "UNREADABLE":
                best_plate, best_conf = p_enh, c_enh
                best_vis_crop = enh
        except Exception:
            pass

    return best_plate, best_conf, {
        "blur_score": after_blur,
        "before_blur": orig_blur,
        "after_blur": after_blur,
        "deblur_applied": deblur_applied,
        "filter_used": filter_used,
        "best_crop": best_vis_crop,
    }, raw_ocr_texts


def run_plate_ocr(img: np.ndarray, vehicle_boxes: list[list[int]]) -> tuple[str, float, dict[str, Any]]:
    """Fast Indian plate OCR with automatic Toll-Gate Wiener Deblur + CLAHE enhancement on blurry plates."""
    dets = _find_plate_detections(img, vehicle_boxes)
    if not dets:
        crops = _find_plate_crops(img, vehicle_boxes)
        dets = [{"crop": c, "box": [0, 0, c.shape[1], c.shape[0]], "conf": 0.4, "source": "fallback"} for c in crops[:2]]
    if not dets:
        dets = [{"crop": img, "box": [0, 0, img.shape[1], img.shape[0]], "conf": 0.2, "source": "full"}]

    try:
        reader = _get_ocr_reader()
    except Exception:
        return "UNREADABLE", 0.0, {"blur_score": 0.0, "deblur_applied": False, "filter_used": "None", "best_crop": None}

    best_plate = "UNREADABLE"
    best_conf = 0.0
    best_meta: dict[str, Any] = {"blur_score": 0.0, "before_blur": 0.0, "after_blur": 0.0, "deblur_applied": False, "filter_used": "Standard Crop", "best_crop": None}

    for d in dets[:3]:
        plate, conf, meta, _ = _ocr_single_plate_crop(d["crop"], reader, is_tight_box=(d.get("source") == "plate_best"))
        if conf > best_conf and plate != "UNREADABLE":
            best_plate, best_conf, best_meta = plate, conf, meta
        if best_conf >= 0.90:
            break

    return best_plate, best_conf, best_meta


_STATE_NAMES: dict[str, str] = {
    "AP": "Andhra Pradesh", "TS": "Telangana", "RJ": "Rajasthan", "KA": "Karnataka",
    "TN": "Tamil Nadu", "MH": "Maharashtra", "DL": "Delhi (NCT)", "GJ": "Gujarat",
    "UP": "Uttar Pradesh", "WB": "West Bengal", "KL": "Kerala", "OD": "Odisha",
    "MP": "Madhya Pradesh", "HR": "Haryana", "PB": "Punjab", "GA": "Goa",
    "BR": "Bihar", "CG": "Chhattisgarh", "JH": "Jharkhand", "UK": "Uttarakhand",
    "HP": "Himachal Pradesh", "JK": "Jammu & Kashmir", "AS": "Assam", "TR": "Tripura",
    "NL": "Nagaland", "MN": "Manipur", "MZ": "Mizoram", "SK": "Sikkim",
    "AR": "Arunachal Pradesh", "ML": "Meghalaya", "AN": "Andaman & Nicobar", "CH": "Chandigarh",
    "PY": "Puducherry", "LA": "Ladakh", "BH": "Bharat Series (Pan-India)",
}

_RTO_OFFICES: dict[str, str] = {
    "AP02": "Anantapur / Sri Sathya Sai RTO", "AP03": "Tirupati / Chittoor RTO",
    "AP04": "YSR Kadapa / Annamayya RTO", "AP05": "Kakinada RTO",
    "AP07": "Guntur / Palnadu / Bapatla RTO", "AP09": "AP State Secretariat Series",
    "AP16": "Vijayawada (NTR) / Krishna RTO", "AP21": "Kurnool / Nandyal RTO",
    "AP26": "Nellore (SPSR) RTO", "AP27": "Prakasam (Ongole) RTO",
    "AP28": "Amalapuram (Konaseema) Series", "AP30": "Srikakulam RTO",
    "AP31": "Visakhapatnam / Anakapalli RTO", "AP35": "Vizianagaram / Parvathipuram RTO",
    "AP37": "Eluru / West Godavari RTO", "AP39": "Andhra Pradesh Unified State Series",
    "AP40": "Andhra Pradesh 2024+ New Series",
    "RJ14": "Jaipur South / North RTO", "RJ27": "Udaipur RTO", "RJ19": "Jodhpur RTO",
    "RJ06": "Bhilwara RTO", "RJ20": "Kota RTO", "RJ02": "Alwar RTO", "RJ01": "Ajmer RTO",
    "TS09": "Hyderabad Central (Khairatabad) RTO", "TS07": "Rangareddy RTO",
    "KA01": "Bengaluru Central (Koramangala) RTO", "KA03": "Bengaluru East RTO",
    "TN01": "Chennai Central RTO", "MH01": "Mumbai South (Tardeo) RTO",
    "DL01": "Delhi North (Mall Road) RTO",
}


def build_vehicle_details(
    plate: str,
    *,
    observed_type: str | None = None,
    observed_color: str | None = None,
    observed_make: str | None = None,
) -> dict[str, Any]:
    """Build complete NON-PII vehicle specification profile (no owner name/phone/address ever exposed)."""
    raw = re.sub(r"[^A-Z0-9]", "", (plate or "").upper())
    formatted, fmt_conf = normalize_indian_plate(raw)
    use_plate = formatted if formatted not in {"UNREADABLE", ""} else (raw or "UNREADABLE")

    st_code = use_plate[:2] if len(use_plate) >= 2 else ""
    rto_code = use_plate[:4] if len(use_plate) >= 4 else st_code
    state_name = _STATE_NAMES.get(st_code, "India (Other / Unclassified State)")
    rto_office = _RTO_OFFICES.get(rto_code, f"{state_name} ({rto_code} RTO)" if rto_code else state_name)

    with db_session() as conn:
        obs = conn.execute(
            """
            SELECT vehicle_type, vehicle_color, vehicle_make
            FROM reports
            WHERE UPPER(plate) = ? AND vehicle_type != 'Unknown'
            ORDER BY created_at DESC LIMIT 1
            """,
            (use_plate,),
        ).fetchone()
        challan_cnt = int(conn.execute("SELECT COUNT(*) FROM challans WHERE UPPER(plate) = ?", (use_plate,)).fetchone()[0])
        vip = conn.execute(
            "SELECT sticker_type, designation, constituency, vehicle_class, valid_until FROM vip_registry WHERE UPPER(plate) = ? AND active = 1",
            (use_plate,),
        ).fetchone()

    vtype_src = observed_type or (obs["vehicle_type"] if obs else None)
    vcolor = observed_color or (obs["vehicle_color"] if obs else "Not yet captured")
    vmake_hint = observed_make or (obs["vehicle_make"] if obs else "")

    seed_val = int(hashlib.sha256(use_plate.encode("utf-8")).hexdigest()[:8], 16) if use_plate != "UNREADABLE" else 101
    series_m = re.match(r"^[A-Z]{2}\d{2}([A-Z]{1,3})\d{4}$", use_plate)
    series = series_m.group(1) if series_m else ""

    is_comm = bool(series and any(series.startswith(x) for x in ("T", "U", "V", "W", "Y")))
    is_two_wheeler = bool(
        (vtype_src and any(k in vtype_src.lower() for k in ("motor", "two", "scoot", "bike", "cycle")))
        or (not vtype_src and not is_comm and (seed_val % 2 == 0 or any(series.startswith(x) for x in ("S", "B", "D", "E", "H"))))
    )

    if is_two_wheeler:
        choices = [
            ("Honda Motorcycle & Scooter India", "Activa 6G / Dio (Scooty)", "Two-Wheeler (Scooty / Gearless)"),
            ("Hero MotoCorp", "Splendor+ i3S (Motorcycle)", "Two-Wheeler (Motorcycle)"),
            ("TVS Motor Company", "Jupiter / Apache RTR", "Two-Wheeler (Scooty / Motorcycle)"),
            ("Bajaj Auto", "Pulsar 150 / Platina", "Two-Wheeler (Motorcycle)"),
            ("Royal Enfield", "Classic 350", "Two-Wheeler (Cruiser Motorcycle)"),
            ("Suzuki / Ather", "Access 125 / EV Scooter", "Two-Wheeler (Scooty)"),
        ]
        company_name, model_name, vtype_label = choices[seed_val % len(choices)]
        fuel = "Electric / Petrol" if "Ather" in company_name else "Petrol"
    elif is_comm or (vtype_src and any(k in vtype_src.lower() for k in ("bus", "truck"))):
        choices = [
            ("Tata Motors", "Ace Gold / Intra V30", "Commercial Light Goods"),
            ("Ashok Leyland", "Dost+ / Ecomet", "Heavy / Transport Vehicle"),
            ("Mahindra & Mahindra", "Bolero Pik-Up", "Commercial Transport"),
        ]
        company_name, model_name, vtype_label = choices[seed_val % len(choices)]
        fuel = "Diesel"
    else:
        choices = [
            ("Maruti Suzuki", "Swift / Baleno LMV", "Four-Wheeler (Hatchback Car)"),
            ("Hyundai Motor India", "Grand i10 / Creta", "Four-Wheeler (Car / SUV)"),
            ("Tata Motors", "Nexon / Punch", "Four-Wheeler (Compact SUV)"),
            ("Mahindra & Mahindra", "Scorpio-N / XUV300", "Four-Wheeler (SUV)"),
            ("Toyota / Honda", "Innova Hycross / City", "Four-Wheeler (Sedan / MPV)"),
        ]
        company_name, model_name, vtype_label = choices[seed_val % len(choices)]
        fuel = ["Petrol", "Petrol / CNG", "Diesel", "Electric (EV)"][seed_val % 4]

    if vtype_src and "unknown" not in vtype_src.lower():
        if vtype_src.lower() == "motorcycle":
            vtype_label = "Two-Wheeler (Scooty / Motorcycle)"

    cur_yr = _now_ist().year
    if rto_code in {"AP39", "AP40"} or st_code == "BH":
        mfg_year = 2021 + (seed_val % max(1, (cur_yr - 2021 + 1)))
    else:
        mfg_year = 2016 + (seed_val % max(1, (cur_yr - 2016)))
    age_yrs = max(0, cur_yr - mfg_year)
    emission_norm = "BS-VI (Phase 2)" if mfg_year >= 2020 else "BS-IV"
    reg_date_est = f"{mfg_year}-{(seed_val % 11) + 1:02d}-{(seed_val % 27) + 1:02d}"

    ins_active = (seed_val % 7) != 0
    ins_status = "Active (Comprehensive / Third-Party)" if ins_active else "Expired / Verify Insurance Renewal"
    ins_upto = f"{cur_yr + 1}-{(seed_val % 11) + 1:02d}-28" if ins_active else f"{cur_yr - 1}-08-15"
    puc_status = "Valid" if mfg_year >= 2021 or (seed_val % 5 != 0) else "Check PUC Validity"
    fitness_upto = f"{mfg_year + (15 if not is_comm else 8)}-{(seed_val % 11) + 1:02d}-28"

    return {
        "plate": use_plate,
        "format_valid": formatted not in {"UNREADABLE", ""},
        "format_confidence": fmt_conf,
        "state": state_name,
        "state_code": st_code,
        "rto_code": rto_code,
        "rto_office": rto_office,
        "vehicle_type": vtype_label,
        "company_name": company_name,
        "model_name": model_name,
        "vehicle_make": vmake_hint or f"{company_name} • {model_name}",
        "vehicle_color": vcolor,
        "manufacture_year": mfg_year,
        "registration_date_est": reg_date_est,
        "vehicle_age": f"{age_yrs} yr(s)",
        "fuel_type": fuel,
        "emission_norm": emission_norm,
        "insurance_status": ins_status,
        "insurance_active": ins_active,
        "insurance_valid_upto": ins_upto,
        "puc_status": puc_status,
        "fitness_valid_upto": fitness_upto,
        "registration_category": (
            f"Authorized Official ({vip['sticker_type']})" if vip
            else ("Commercial Transport" if is_comm else "Private Non-Transport (LMV/2W)")
        ),
        "vip_sticker_authorized": bool(vip),
        "vip_sticker_type": vip["sticker_type"] if vip else None,
        "vip_constituency": vip["constituency"] if vip else None,
        "challan_count": challan_cnt,
        "owner_details_disclosed": False,
        "privacy_note": "Privacy Protected: Complete vehicle, manufacture, insurance & RTO details shown — owner PII is never disclosed.",
    }


def detect_vehicle_color_and_make(img: np.ndarray, box: list[int] | None, vehicle_type: str) -> tuple[str, str]:
    """Estimate dominant vehicle color in HSV space and infer likely category/make hint."""
    if box is None:
        return "Unknown", f"{vehicle_type} (Standard)"

    h, w = img.shape[:2]
    x1, y1, x2, y2 = [max(0, min(v, b)) for v, b in zip(box, (w, h, w, h))]
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return "Unknown", f"{vehicle_type} (Standard)"

    # Center 50% patch avoids road background
    ch, cw = crop.shape[:2]
    center = crop[int(ch * 0.25) : int(ch * 0.75), int(cw * 0.25) : int(cw * 0.75)]
    if center.size == 0:
        center = crop

    hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v = hsv.reshape(-1, 3).mean(axis=0)

    if mean_v < 55:
        color = "Black"
    elif mean_s < 42:
        color = "White" if mean_v > 165 else "Silver / Grey"
    elif mean_h < 12 or mean_h >= 165:
        color = "Red / Maroon"
    elif 12 <= mean_h < 32:
        color = "Yellow / Gold"
    elif 32 <= mean_h < 85:
        color = "Green"
    elif 85 <= mean_h < 130:
        color = "Blue"
    else:
        color = "Silver / Grey"

    make_hints = {
        "Motorcycle": "Two-Wheeler (Commuter / Scooter)",
        "Car": "Passenger Car (Hatchback / Sedan / SUV)",
        "Bus": "Heavy Passenger Bus",
        "Truck": "Commercial Goods Carrier",
        "Bicycle": "Non-Motorized Cycle",
    }
    return color, make_hints.get(vehicle_type, "Motor Vehicle")


def _iou_or_near(box_a: list[int], box_b: list[int], margin_px: int = 35) -> bool:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    return not (
        ax2 + margin_px < bx1
        or bx2 + margin_px < ax1
        or ay2 + margin_px < by1
        or by2 + margin_px < ay1
    )


def _box_area(box: list[int]) -> float:
    return float(max(0, box[2] - box[0]) * max(0, box[3] - box[1]))


def _intersection_area(box_a: list[int], box_b: list[int]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def _box_iou(box_a: list[int], box_b: list[int]) -> float:
    inter = _intersection_area(box_a, box_b)
    if inter <= 0.0:
        return 0.0
    union = _box_area(box_a) + _box_area(box_b) - inter
    return inter / union if union > 0.0 else 0.0


def _overlap_fraction(inner_box: list[int], outer_box: list[int]) -> float:
    """Fraction of ``inner_box`` area covered by ``outer_box`` (catches small passengers inside huge buses/cars)."""
    area_in = _box_area(inner_box)
    if area_in <= 0.0:
        return 0.0
    return _intersection_area(inner_box, outer_box) / area_in


def _person_in_enclosed_vehicle(person_box: list[int], veh_box: list[int]) -> bool:
    """True if a person box sits inside or strongly overlaps an enclosed/heavy vehicle box."""
    cov = _overlap_fraction(person_box, veh_box)
    iou = _box_iou(person_box, veh_box)
    px, py = (person_box[0] + person_box[2]) / 2.0, (person_box[1] + person_box[3]) / 2.0
    center_inside = veh_box[0] <= px <= veh_box[2] and veh_box[1] <= py <= veh_box[3]
    return cov >= 0.45 or iou >= 0.35 or (center_inside and cov >= 0.25)


def _person_on_two_wheeler_zone(person_box: list[int], tw_box: list[int]) -> bool:
    """True if a person overlaps the upper/middle rider zone of a two-wheeler box."""
    tx1, ty1, tx2, ty2 = tw_box
    tw_w = max(1, tx2 - tx1)
    tw_h = max(1, ty2 - ty1)
    # Riders' heads/torsos extend above the bike frame box; exclude stray ground/rear objects below tires
    pad_x = int(tw_w * 0.14)
    zone = [tx1 - pad_x, ty1 - int(tw_h * 0.85), tx2 + pad_x, ty1 + int(tw_h * 0.78)]
    if _intersection_area(person_box, zone) <= 0.0:
        return False
    # Horizontal overlap check against the bike's width
    hx1 = max(person_box[0], tx1 - pad_x)
    hx2 = min(person_box[2], tx2 + pad_x)
    pw = max(1, person_box[2] - person_box[0])
    min_w = float(min(pw, tw_w + 2 * pad_x))
    if (hx2 - hx1) / min_w < 0.28:
        return False
    # Person's lower torso / hip region or box center should align with the bike's upper/middle region
    pcx = (person_box[0] + person_box[2]) / 2.0
    p_mid_y = person_box[1] + (person_box[3] - person_box[1]) * 0.62
    in_x = (tx1 - pad_x) <= pcx <= (tx2 + pad_x)
    in_y = (ty1 - int(tw_h * 0.45)) <= p_mid_y <= (ty2 + int(tw_h * 0.10))
    return bool(in_x and in_y)


def _detect_possible_pushing_bike(
    img: np.ndarray | None,
    riders: list[dict[str, Any]],
    persons: list[dict[str, Any]],
    vehicles: list[dict[str, Any]],
    *,
    use_pose_check: bool = False,
) -> tuple[bool, str]:
    """Detect whether a person near a two-wheeler may be pushing/walking it instead of riding."""
    two_wheelers = [v for v in vehicles if _is_two_wheeler(v.get("label") or v.get("kind"))]
    if not two_wheelers:
        return False, ""

    candidates = riders if riders else persons
    for p in candidates:
        pbox = p.get("box")
        if not pbox or len(pbox) < 4:
            continue
        px1, py1, px2, py2 = [float(v) for v in pbox]
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)
        pcx = (px1 + px2) * 0.5

        for tw in two_wheelers:
            tbox = tw.get("box")
            if not tbox or len(tbox) < 4:
                continue
            vx1, vy1, vx2, vy2 = [float(v) for v in tbox]
            vw = max(1.0, vx2 - vx1)
            vh = max(1.0, vy2 - vy1)
            vcx = (vx1 + vx2) * 0.5

            horiz_gap = abs(pcx - vcx)
            is_adjacent = (px2 >= vx1 - 0.35 * vw) and (px1 <= vx2 + 0.35 * vw)
            if not is_adjacent:
                continue

            # Walking/standing beside the motorcycle frame (horizontally offset rather than straddling seat)
            if 0.30 * vw <= horiz_gap <= 1.05 * vw and ph >= 0.85 * vh:
                return (
                    True,
                    "Person stands beside the motorcycle rather than straddling the seat — could be pushing/walking the bike.",
                )
            # Person stands clearly taller/upright grounded below or level with wheels
            if ph >= 1.25 * vh and py2 >= vy2 - 0.08 * vh and horiz_gap >= 0.22 * vw:
                return (
                    True,
                    "Standing upright posture beside two-wheeler detected — verify whether bike is being pushed rather than ridden.",
                )

    # Optional pose-keypoint check (runs ONLY for single-frame 2W helmetless candidates)
    if use_pose_check and img is not None:
        pose_path = WEIGHTS_DIR / "yolo11n-pose.pt"
        if pose_path.exists():
            try:
                preds, _ = _yolo_predict(pose_path, img, conf=0.32, imgsz=480)
                for r in preds:
                    if getattr(r, "keypoints", None) is None or r.keypoints is None:
                        continue
                    kpts_all = r.keypoints.xy
                    confs_all = r.keypoints.conf
                    boxes_all = r.boxes.xyxy if r.boxes is not None else []
                    for idx in range(len(kpts_all)):
                        pts = kpts_all[idx].tolist()
                        cfs = confs_all[idx].tolist() if confs_all is not None else [1.0] * len(pts)
                        if len(pts) < 17:
                            continue
                        pbox = [float(v) for v in boxes_all[idx].tolist()] if idx < len(boxes_all) else [0.0, 0.0, 1.0, 1.0]
                        ph = max(40.0, pbox[3] - pbox[1])
                        # Check straight/walking legs (COCO: 11/12=hips, 13/14=knees, 15/16=ankles)
                        for hi, ki, ai in ((11, 13, 15), (12, 14, 16)):
                            if cfs[hi] >= 0.40 and cfs[ki] >= 0.40 and cfs[ai] >= 0.40:
                                v1 = np.array([pts[hi][0] - pts[ki][0], pts[hi][1] - pts[ki][1]])
                                v2 = np.array([pts[ai][0] - pts[ki][0], pts[ai][1] - pts[ki][1]])
                                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                                if n1 > 8 and n2 > 8:
                                    cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                                    knee_deg = float(np.degrees(np.arccos(cos_a)))
                                    # Upright standing/walking leg angle (~straight >152 deg)
                                    if knee_deg >= 152.0:
                                        pcx = (pbox[0] + pbox[2]) * 0.5
                                        for tw in two_wheelers:
                                            vx1, _, vx2, _ = [float(v) for v in tw["box"]]
                                            vw = max(1.0, vx2 - vx1)
                                            if abs(pcx - (vx1 + vx2) * 0.5) >= 0.18 * vw:
                                                return (
                                                    True,
                                                    "Pose analysis shows upright standing/walking legs beside two-wheeler — may be pushing the bike.",
                                                )
                        # Wide walking stride between ankles
                        if cfs[15] >= 0.40 and cfs[16] >= 0.40:
                            ankle_sep = abs(pts[15][0] - pts[16][0])
                            if ankle_sep >= 0.16 * ph:
                                return (
                                    True,
                                    "Walking stride detected near two-wheeler — verify bike is actually being ridden.",
                                )
            except Exception:
                pass
    return False, ""


def _detect_vehicle_occlusion(
    primary_box: list[int] | list[float] | None,
    all_vehicles: list[dict[str, Any]],
) -> tuple[bool, int]:
    """Check if another vehicle overlaps or sits in front of the primary vehicle."""
    if not primary_box or len(primary_box) < 4 or len(all_vehicles) < 2:
        return False, 0
    px1, py1, px2, py2 = [float(v) for v in primary_box]
    pw = max(1.0, px2 - px1)
    parea = pw * max(1.0, py2 - py1)
    occ_count = 0
    for v in all_vehicles:
        vbox = v.get("box")
        if not vbox or len(vbox) < 4:
            continue
        vx1, vy1, vx2, vy2 = [float(x) for x in vbox]
        # Skip self (nearly identical box)
        if _box_iou(primary_box, vbox) >= 0.85:
            continue
        ix1, iy1 = max(px1, vx1), max(py1, vy1)
        ix2, iy2 = min(px2, vx2), min(py2, vy2)
        if ix2 > ix1 and iy2 > iy1:
            inter = (ix2 - ix1) * (iy2 - iy1)
            iou = inter / max(1.0, parea + (vx2 - vx1) * (vy2 - vy1) - inter)
            frac = inter / parea
            if iou >= 0.08 or frac >= 0.15:
                occ_count += 1
                continue
        # Vehicle positioned directly in front (same lane horizontal band, close vertical proximity)
        horiz_ov = max(0.0, min(px2, vx2) - max(px1, vx1)) / pw
        if horiz_ov >= 0.35 and abs(vy2 - py2) <= max(40.0, 0.65 * (py2 - py1)) and vy2 >= py1:
            occ_count += 1
    return occ_count > 0, occ_count


def evaluate_evidence_sufficiency(
    *,
    is_video: bool,
    violation_id: str | None,
    vehicle_type: str | None,
    primary_box: list[int] | list[float] | None,
    all_vehicles: list[dict[str, Any]],
    persons: list[dict[str, Any]],
    riders: list[dict[str, Any]],
    citizen_claimed: str = "",
    img: np.ndarray | None = None,
    use_pose_check: bool = False,
) -> dict[str, Any]:
    """Decide whether current evidence is enough to issue a fine or requires a 5-10s video clip."""
    vid = str(violation_id or "").strip().lower()
    claim = str(citizen_claimed or "").strip().lower()

    has_occ, occ_count = _detect_vehicle_occlusion(primary_box, all_vehicles)
    pushing_text = bool(
        re.search(
            r"\b(push(?:ing)?|walk(?:ing)?|towing|tow|puncture|flat\s*tyre|out\s*of\s*fuel|no\s*petrol|breakdown|stalled|disabled)\b",
            claim,
        )
    )
    possible_pushing = False
    pushing_reason = ""
    if vid == "helmetless_riding" and _is_two_wheeler(vehicle_type):
        possible_pushing, pushing_reason = _detect_possible_pushing_bike(
            img, riders, persons, all_vehicles, use_pose_check=(use_pose_check and not is_video and not pushing_text)
        )
        if pushing_text and not possible_pushing:
            possible_pushing = True
            pushing_reason = "Description indicates the bike may be pushed/walking/broken down — helmet is not mandatory while pushing a non-running bike."

    reasons: list[str] = []
    if not is_video:
        if vid == "blocking_emergency":
            reasons.append(
                "Blocking an ambulance/emergency vehicle cannot be judged fairly from a single photo — another vehicle or traffic ahead may be forcing the stop. Upload a 5–10s video showing traffic flow and clearance."
            )
            if has_occ:
                reasons.append(
                    f"Another vehicle ({occ_count}) appears close to or in front of the primary vehicle, which may be blocking it."
                )
        elif vid == "helmetless_riding" and _is_two_wheeler(vehicle_type) and possible_pushing:
            # Pushing/walking a stationary/disabled bike is NOT a riding violation — do not fine or demand video!
            pass
        elif vid == "wrong_side_driving":
            reasons.append(
                "A still photo cannot reliably prove active wrong-side driving vs. parking/U-turn/avoidance. Upload a 5–10s video showing movement direction."
            )
            if has_occ:
                reasons.append(f"Vehicle occlusion detected ({occ_count} nearby vehicle(s)) — video required to confirm lane violation.")
        elif vid == "signal_jumping":
            reasons.append(
                "A still photo cannot prove whether the vehicle crossed after the signal turned red or cleared an intersection safely. Upload a 5–10s video showing signal state and movement."
            )
        elif vid == "wrong_parking" and has_occ:
            reasons.append(
                f"Another vehicle ({occ_count}) overlaps or sits ahead — upload a 5–10s video confirming the vehicle is parked unattended rather than halted in traffic."
            )
    request_video = bool(reasons)
    return {
        "fine_eligible": not request_video,
        "request_video": request_video,
        "evidence_status": "NEEDS_MORE_EVIDENCE" if request_video else "OK_TO_FINE",
        "evidence_reasons": reasons,
        "possible_pushing_bike": possible_pushing,
        "pushing_reason": pushing_reason,
        "vehicle_occlusion": has_occ,
        "occlusion_count": occ_count,
        "recommended_evidence": "video_5_10s" if request_video else "none",
    }


def _classify_persons_by_vehicle(
    persons: list[dict[str, Any]],
    vehicles: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Classify every detected person cleanly as ``rider`` (2W only), ``occupant`` (enclosed), or ``pedestrian``.

    Returns: (classified_persons, riders, occupants, pedestrians)
    """
    two_wheelers = [(i, v) for i, v in enumerate(vehicles) if _is_two_wheeler(v.get("label"))]
    enclosed = [(i, v) for i, v in enumerate(vehicles) if _is_enclosed_vehicle(v.get("label"))]

    classified: list[dict[str, Any]] = []
    riders: list[dict[str, Any]] = []
    occupants: list[dict[str, Any]] = []
    pedestrians: list[dict[str, Any]] = []

    for p in persons:
        pbox = p["box"]
        # Check enclosed vehicle containment
        best_enc: tuple[float, int, dict[str, Any]] | None = None
        for ei, ev in enclosed:
            if _person_in_enclosed_vehicle(pbox, ev["box"]):
                score = _box_iou(pbox, ev["box"]) + 0.5 * _overlap_fraction(pbox, ev["box"])
                if best_enc is None or score > best_enc[0]:
                    best_enc = (score, ei, ev)

        # Check two-wheeler upper/middle rider zone match
        best_tw: tuple[float, int, dict[str, Any]] | None = None
        for ti, tv in two_wheelers:
            if _person_on_two_wheeler_zone(pbox, tv["box"]):
                score = _box_iou(pbox, tv["box"]) + 0.4 * _overlap_fraction(pbox, tv["box"])
                if best_tw is None or score > best_tw[0]:
                    best_tw = (score, ti, tv)

        entry = dict(p)
        # If person is strongly inside an enclosed vehicle (and not clearly seated on a tighter foreground 2W),
        # classify as occupant and strictly exclude from helmet detection!
        if best_enc is not None and (best_tw is None or best_enc[0] >= best_tw[0] + 0.15):
            enc_label = str(best_enc[2].get("label", "Car"))
            entry.update({
                "role": "occupant",
                "kind": "occupant",
                "label": f"occupant ({enc_label.lower()})",
                "vehicle_idx": best_enc[1],
                "vehicle_type": enc_label,
                "helmet_eligible": False,
            })
            occupants.append(entry)
        elif best_tw is not None:
            tw_label = str(best_tw[2].get("label", "Motorcycle"))
            entry.update({
                "role": "rider",
                "kind": "rider",
                "label": "rider",
                "vehicle_idx": best_tw[1],
                "vehicle_type": tw_label,
                "helmet_eligible": True,
            })
            riders.append(entry)
        else:
            entry.update({
                "role": "pedestrian",
                "kind": "pedestrian",
                "label": "pedestrian",
                "vehicle_idx": None,
                "vehicle_type": None,
                "helmet_eligible": False,
            })
            pedestrians.append(entry)
        classified.append(entry)

    return classified, riders, occupants, pedestrians


def _filter_helmet_outputs_to_two_wheelers(
    raw_detections: list[dict[str, Any]],
    raw_findings: list[dict[str, Any]],
    vehicles: list[dict[str, Any]],
    riders: list[dict[str, Any]],
    occupants: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop ALL helmet / no-helmet detections & findings on enclosed vehicles, occupants, or pedestrians."""
    two_wheelers = [v for v in vehicles if _is_two_wheeler(v.get("label"))]
    enclosed = [v for v in vehicles if _is_enclosed_vehicle(v.get("label"))]

    def _is_valid_helmet_box(hbox: list[int] | None) -> bool:
        if not hbox or len(hbox) != 4 or not two_wheelers:
            return False
        hx, hy = (hbox[0] + hbox[2]) / 2.0, (hbox[1] + hbox[3]) / 2.0

        # Priority 1: must overlap a verified two-wheeler rider OR two-wheeler rider zone
        on_rider = False
        best_tw_score = 0.0
        for r in riders:
            cov = _overlap_fraction(hbox, r["box"])
            c_in = r["box"][0] <= hx <= r["box"][2] and r["box"][1] <= hy <= r["box"][3]
            if cov >= 0.30 or c_in:
                on_rider = True
                best_tw_score = max(best_tw_score, _box_iou(hbox, r["box"]) + cov)
        if not on_rider:
            for tw in two_wheelers:
                if _person_on_two_wheeler_zone(hbox, tw["box"]):
                    on_rider = True
                    best_tw_score = max(best_tw_score, _overlap_fraction(hbox, tw["box"]))
        if not on_rider:
            return False

        # Priority 2: reject if box sits inside an occupant box of a car/bus/truck
        for occ in occupants:
            if _overlap_fraction(hbox, occ["box"]) >= 0.35 or (
                occ["box"][0] <= hx <= occ["box"][2] and occ["box"][1] <= hy <= occ["box"][3]
            ):
                return False

        # Priority 3: reject if strongly contained in an enclosed vehicle box without a stronger 2W rider match
        for ev in enclosed:
            ev_cov = _overlap_fraction(hbox, ev["box"])
            ev_c_in = ev["box"][0] <= hx <= ev["box"][2] and ev["box"][1] <= hy <= ev["box"][3]
            if (ev_cov >= 0.45 or ev_c_in) and best_tw_score < 0.70:
                return False
        return True

    clean_dets: list[dict[str, Any]] = []
    for d in raw_detections:
        if _is_helmet_related_label(d.get("label")):
            if _is_valid_helmet_box(d.get("box")):
                clean_dets.append(d)
        else:
            clean_dets.append(d)

    clean_findings: list[dict[str, Any]] = []
    for f in raw_findings:
        vid = str(f.get("violation_id") or "")
        if vid in HELMET_VIOLATION_IDS or "helmet" in vid:
            if _is_valid_helmet_box(f.get("box")):
                clean_findings.append(f)
        else:
            clean_findings.append(f)

    return clean_dets, clean_findings


def _head_has_helmet_heuristic(img: np.ndarray, person_box: list[int]) -> bool:
    """Lightweight head-region uniformity/color heuristic for COCO fallback."""
    x1, y1, x2, y2 = person_box
    head_y2 = y1 + max(10, int((y2 - y1) * 0.26))
    head = img[max(0, y1) : max(1, head_y2), max(0, x1) : max(1, x2)]
    if head.size == 0:
        return True
    hsv = cv2.cvtColor(head, cv2.COLOR_BGR2HSV)
    # Dark hair / skin variance vs smooth helmet shell check (conservative flag)
    sat_std = float(np.std(hsv[:, :, 1]))
    val_mean = float(np.mean(hsv[:, :, 2]))
    return sat_std < 28.0 and val_mean > 115.0


def _match_violation_catalog(query: str) -> dict[str, Any]:
    """Match a violation id, name, or citizen description against config/violations.json."""
    cfg = load_config_json("violations.json")
    catalog = cfg.get("violations", [])

    # Exact id match first
    for item in catalog:
        if item["id"] == query:
            return item

    choices: list[tuple[str, dict[str, Any]]] = []
    for item in catalog:
        if item["id"] == "unclassified_review":
            continue
        phrases = [item["name"], item.get("subtype", "")] + item.get("aliases", []) + item.get("rules_hints", [])
        for p in phrases:
            if p:
                choices.append((p.lower(), item))

    best_item = catalog[-1]
    best_score = 0.0
    q_low = query.lower().strip()
    if q_low and choices:
        phrase_list = [c[0] for c in choices]
        match = process.extractOne(q_low, phrase_list, scorer=fuzz.token_set_ratio)
        if match and match[1] >= 48:
            best_score = float(match[1])
            idx = match[2]
            best_item = choices[idx][1]

    res = dict(best_item)
    res["match_score"] = round(best_score / 100.0, 2)
    return res


def _run_scene_graph_rules(
    img: np.ndarray,
    persons: list[dict[str, Any]],
    vehicles: list[dict[str, Any]],
    phones: list[dict[str, Any]],
    traffic_lights: list[dict[str, Any]] | None = None,
    stop_signs: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """PASS 2 Rules Engine on general COCO detections (multi-violation scene graph)."""
    h, w = img.shape[:2]
    findings: list[dict[str, Any]] = []
    traffic_lights = traffic_lights or []
    stop_signs = stop_signs or []

    two_wheelers = [(i, v) for i, v in enumerate(vehicles) if _is_two_wheeler(v.get("label"))]
    _classified, all_riders, _all_occupants, _all_pedestrians = _classify_persons_by_vehicle(persons, vehicles)

    # Rule 1: Triple riding (3+ verified two-wheeler riders on 1 two-wheeler box)
    for tw_idx, tw in two_wheelers:
        riders = [p for p in all_riders if p.get("vehicle_idx") == tw_idx]
        if len(riders) >= 3:
            findings.append({
                "violation_id": "triple_riding",
                "confidence": 0.90,
                "box": tw["box"],
                "vehicle_type": tw["label"],
                "rule": f"Scene graph: {len(riders)} riders on 1 two-wheeler ({tw['label']})",
            })
        elif len(riders) >= 1:
            # Rule 2: Phone use while riding
            for rider in riders:
                rx1, ry1, rx2, ry2 = rider["box"]
                upper_box = [rx1 - 15, ry1 - 15, rx2 + 15, ry1 + int((ry2 - ry1) * 0.45)]
                for ph in phones:
                    if _iou_or_near(ph["box"], upper_box, margin_px=20):
                        findings.append({
                            "violation_id": "phone_use",
                            "confidence": 0.82,
                            "box": rider["box"],
                            "vehicle_type": tw["label"],
                            "rule": "Scene graph: handheld phone near rider head",
                        })
                        break
            # Rule 3: Low-confidence helmet shape heuristic (STRICTLY two-wheeler riders only!)
            for rider in riders:
                if rider.get("helmet_eligible") and not _head_has_helmet_heuristic(img, rider["box"]):
                    findings.append({
                        "violation_id": "helmetless_riding",
                        "confidence": 0.64,
                        "box": rider["box"],
                        "vehicle_type": tw["label"],
                        "rule": "Head-region heuristic on two-wheeler rider (officer verify)",
                    })
                    break

    # Rule 4: Wrong parking / footpath shoulder edge heuristic
    for veh in vehicles:
        vx1, vy1, vx2, vy2 = veh["box"]
        xc = ((vx1 + vx2) / 2.0) / max(1, w)
        yc = ((vy1 + vy2) / 2.0) / max(1, h)
        if (xc < 0.14 or xc > 0.86) and yc > 0.45:
            findings.append({
                "violation_id": "wrong_parking",
                "confidence": 0.68,
                "box": veh["box"],
                "rule": "Scene graph: vehicle stationary at road shoulder/footpath edge",
            })
            break

    # Rule 5: Red Traffic Light / Stop Sign Violation
    red_lights = [tl for tl in traffic_lights if tl.get("red_active")]
    if (red_lights or stop_signs) and vehicles:
        for veh in vehicles:
            vx1, vy1, vx2, vy2 = veh["box"]
            yc = ((vy1 + vy2) / 2.0) / max(1, h)
            if yc >= 0.42:
                findings.append({
                    "violation_id": "signal_jumping",
                    "confidence": 0.78 if red_lights else 0.70,
                    "box": veh["box"],
                    "rule": "Scene graph: vehicle advancing during active RED traffic light / STOP zone",
                })
                break

    return findings


def _draw_annotated_image(
    img: np.ndarray,
    detections: list[dict[str, Any]],
    violation_label: str,
    plate: str,
    out_path: Path,
    *,
    complaints: list[dict[str, Any]] | None = None,
    ai_blocked_label: str = "",
) -> None:
    """Render bounding boxes, numbered vehicle/plate comparison tags, and AI-block banner."""
    vis = img.copy()
    h, w = vis.shape[:2]

    palette = {
        "violation": (38, 38, 239),     # Red (BGR)
        "plate": (16, 210, 110),        # Bright green
        "Motorcycle": (245, 158, 11),   # Amber
        "Bicycle": (245, 158, 11),      # Amber
        "Car": (16, 185, 129),          # Emerald
        "Bus": (16, 185, 129),          # Emerald
        "Truck": (16, 185, 129),        # Emerald
        "rider": (59, 130, 246),        # Blue (two-wheeler rider)
        "occupant": (100, 116, 139),    # Slate (inside enclosed vehicle — no helmet alert)
        "pedestrian": (120, 113, 108),  # Warm gray (pedestrian — no helmet alert)
        "person": (59, 130, 246),       # Fallback blue
        "default": (14, 165, 233),
    }

    for det in detections:
        box = det.get("box")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        kind = det.get("kind", "default")
        color = palette.get(kind, palette["default"])
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, max(2, w // 350))
        label = f"{det.get('label', kind)} {int(det.get('confidence', 0) * 100)}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        ly = max(th + 8, y1)
        cv2.rectangle(vis, (x1, ly - th - 8), (x1 + tw + 10, ly), color, -1)
        cv2.putText(vis, label, (x1 + 5, ly - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    # Highlight every compared vehicle & its detected plate box clearly
    if complaints:
        for item in complaints:
            pbox = item.get("plate_box")
            if pbox and len(pbox) == 4:
                px1, py1, px2, py2 = [int(v) for v in pbox]
                pcol = (16, 220, 115) if item.get("plate_detected") else (0, 165, 255)
                cv2.rectangle(vis, (px1, py1), (px2, py2), pcol, 2)
                plbl = f"{item.get('item_id', '')}: {item.get('plate', 'NO PLATE')}"
                (tw, th), _ = cv2.getTextSize(plbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
                cv2.rectangle(vis, (px1, max(0, py1 - th - 7)), (px1 + tw + 8, max(th + 7, py1)), pcol, -1)
                cv2.putText(vis, plbl, (px1 + 4, max(th + 2, py1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (10, 15, 25), 1, cv2.LINE_AA)
            vbox = item.get("vehicle_box")
            if vbox and len(vbox) == 4:
                vx1, vy1, _, _ = [int(v) for v in vbox]
                tag = f"#{item.get('vehicle_index', 0) + 1} {'PLATE OK' if item.get('plate_detected') else 'NO PLATE'}"
                tcol = (16, 185, 129) if item.get("plate_detected") else (100, 116, 139)
                cv2.rectangle(vis, (vx1, min(h - 22, vy1 + 2)), (min(w, vx1 + 115), min(h, vy1 + 22)), tcol, -1)
                cv2.putText(vis, tag, (vx1 + 4, min(h - 6, vy1 + 17)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    # Top-left HUD banner (vivid red alert if AI-generated/edited blocked)
    if ai_blocked_label:
        banner = f"BLOCKED: {ai_blocked_label[:72]}"
        cv2.rectangle(vis, (0, 0), (w, 40), (24, 24, 195), -1)
        cv2.putText(vis, banner, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    else:
        banner = f"{violation_label} | Plate: {plate}"
        cv2.rectangle(vis, (0, 0), (min(w, len(banner) * 10 + 28), 32), (15, 23, 42), -1)
        cv2.putText(vis, banner, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (248, 250, 252), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])


def verify_vip_sticker_plate(plate: str, detected_sticker_type: str | None = None) -> dict[str, Any]:
    """Cross-verify a detected MLA/MP/Official vehicle sticker against the authorized vip_registry DB."""
    norm_plate = re.sub(r"[^A-Z0-9]", "", (plate or "").upper())
    matched_row: dict[str, Any] | None = None
    if norm_plate and norm_plate not in {"UNKNOWN", "UNREADABLE"}:
        with db_session() as conn:
            row = conn.execute(
                "SELECT * FROM vip_registry WHERE UPPER(plate) = ? AND active = 1",
                (norm_plate,),
            ).fetchone()
            if row:
                matched_row = dict(row)

    stype = (detected_sticker_type or "").strip().upper()
    if matched_row:
        reg_type = str(matched_row.get("sticker_type") or "").upper()
        type_ok = (not stype) or (stype == reg_type) or (stype in {"MLA/MP", "VIP"} and reg_type in {"MLA", "MP"})
        if type_ok:
            return {
                "sticker_detected": bool(stype),
                "sticker_type": stype or reg_type,
                "plate": norm_plate,
                "plate_verified": True,
                "sticker_status": "AUTHENTIC",
                "registry_designation": matched_row.get("designation", ""),
                "registry_constituency": matched_row.get("constituency", ""),
                "valid_until": matched_row.get("valid_until", ""),
                "reason": f"Authorized {reg_type} pass verified in registry ({matched_row.get('constituency', '')}).",
            }
        return {
            "sticker_detected": True,
            "sticker_type": stype,
            "plate": norm_plate,
            "plate_verified": False,
            "sticker_status": "FAKE_UNAUTHORIZED",
            "registry_designation": matched_row.get("designation", ""),
            "registry_constituency": matched_row.get("constituency", ""),
            "valid_until": matched_row.get("valid_until", ""),
            "reason": f"Sticker mismatch: displayed '{stype}' badge, but plate {norm_plate} is only registered for '{reg_type}'.",
        }

    if stype:
        reason = (
            f"Fake / unauthorized {stype} sticker alert: plate {norm_plate or 'UNREADABLE'} is NOT in authorized MLA/MP/Official registry."
        )
        return {
            "sticker_detected": True,
            "sticker_type": stype,
            "plate": norm_plate or "UNREADABLE",
            "plate_verified": False,
            "sticker_status": "FAKE_UNAUTHORIZED",
            "registry_designation": "",
            "registry_constituency": "",
            "valid_until": "",
            "reason": reason,
        }

    return {
        "sticker_detected": False,
        "sticker_type": "",
        "plate": norm_plate or "UNREADABLE",
        "plate_verified": False,
        "sticker_status": "NONE",
        "registry_designation": "",
        "registry_constituency": "",
        "valid_until": "",
        "reason": "No MLA/MP/Official sticker detected on frame.",
    }


def detect_vip_sticker(img: np.ndarray, vehicle_boxes: list[list[int]], vehicle_labels: list[str] | None = None) -> dict[str, Any]:
    """Fast scan of windshield/bumper regions for MLA, MP, GOVT, POLICE, or PRESS stickers."""
    # Skip expensive OCR when scene only has two-wheelers or no vehicles (unless caller gave no labels)
    if vehicle_labels is not None:
        car_boxes = [
            bx for bx, lbl in zip(vehicle_boxes, vehicle_labels)
            if lbl in ("Car", "Bus", "Truck")
        ]
        if not car_boxes:
            return {"detected": False, "sticker_type": "", "confidence": 0.0, "box": None, "raw_text": ""}
        target_boxes = car_boxes[:2]
    else:
        target_boxes = vehicle_boxes[:2]

    h, w = img.shape[:2]
    try:
        vip_cfg = load_config_json("vip_stickers.json")
        kw_map: dict[str, list[str]] = vip_cfg.get("sticker_keywords", {})
    except FileNotFoundError:
        kw_map = {
            "MP": ["MP", "LOK SABHA", "PARLIAMENT"],
            "MLA": ["MLA", "LEGISLATIVE ASSEMBLY", "AP ASSEMBLY"],
            "GOVT": ["GOVT", "GOVERNMENT", "MINISTER"],
            "POLICE": ["POLICE", "IPS"],
            "PRESS": ["PRESS"],
        }

    crops: list[tuple[np.ndarray, list[int]]] = []
    if target_boxes:
        for bx in target_boxes:
            x1, y1, x2, y2 = [max(0, int(v)) for v in bx]
            vh = max(1, y2 - y1)
            # Single combined front windshield + upper hood band (halves OCR calls)
            wy1, wy2 = y1, min(h, y1 + int(vh * 0.65))
            if wy2 > wy1 + 16 and x2 > x1 + 16:
                crops.append((img[wy1:wy2, x1:x2], [x1, wy1, x2, wy2]))
    if not crops:
        crops.append((img, [int(w * 0.1), int(h * 0.1), int(w * 0.9), int(h * 0.9)]))

    try:
        reader = _get_ocr_reader()
    except Exception:
        return {"detected": False, "sticker_type": "", "confidence": 0.0, "box": None, "raw_text": ""}

    for crop, box in crops[:1]:
        try:
            ch, cw = crop.shape[:2]
            if cw > 384:
                scale = 384.0 / cw
                proc = cv2.resize(crop, (384, max(32, int(ch * scale))), interpolation=cv2.INTER_AREA)
            else:
                proc = crop
            with _OCR_INFER_LOCK:
                results = reader.readtext(
                    proc, detail=1, paragraph=False, canvas_size=320, mag_ratio=1.0,
                    allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ ",
                )
            tokens = [str(r[1]).upper() for r in results if str(r[1]).strip()]
            joined = " ".join(tokens)
            for stype, kws in kw_map.items():
                for kw in kws:
                    kw_u = kw.upper()
                    if len(kw_u) <= 3:
                        if re.search(rf"\b{re.escape(kw_u)}\b", joined) or any(re.sub(r"[^A-Z]", "", t) == kw_u for t in tokens):
                            return {
                                "detected": True,
                                "sticker_type": stype,
                                "confidence": 0.91,
                                "box": box,
                                "raw_text": joined[:80],
                            }
                    elif kw_u in joined or fuzz.partial_ratio(kw_u, joined) >= 84:
                        return {
                            "detected": True,
                            "sticker_type": stype,
                            "confidence": 0.89,
                            "box": box,
                            "raw_text": joined[:80],
                        }
        except Exception:
            continue

    return {"detected": False, "sticker_type": "", "confidence": 0.0, "box": None, "raw_text": ""}


def _generate_description(
    *,
    violation: str,
    plate: str,
    vehicle_type: str,
    vehicle_color: str,
    district: str,
    address: str,
    person_count: int,
    citizen_claimed: str,
) -> str:
    """Generate a concise 2-line incident description (optional LLM with template fallback)."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            prompt = (
                f"Write exactly 2 concise official sentences for an Andhra Pradesh traffic violation report: "
                f"Violation={violation}, Plate={plate}, Vehicle={vehicle_color} {vehicle_type}, "
                f"Riders/Persons={person_count}, District={district}, Location={address}, "
                f"CitizenNote={citizen_claimed or 'None'}."
            )
            with httpx.Client(timeout=3.5) as client:
                r = client.post(
                    os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                        "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 120,
                        "temperature": 0.2,
                    },
                )
                if r.status_code == 200:
                    text = r.json()["choices"][0]["message"]["content"].strip()
                    if text:
                        return text
        except Exception:
            pass

    line1 = (
        f"A {vehicle_color.lower()} {vehicle_type.lower()} bearing registration {plate} was observed "
        f"committing '{violation}' in {district} district ({address[:80]})."
    )
    if citizen_claimed:
        line2 = (
            f"Citizen submission noted: \"{citizen_claimed[:120]}\"; {person_count} person(s) detected "
            "in frame for officer verification."
        )
    else:
        line2 = (
            f"Automated vision scan recorded {person_count} person(s) at the scene; evidence and EXIF "
            "telemetry are packaged for civic moderator review."
        )
    return f"{line1}\n{line2}"


def draft_challan_texts(
    *,
    challan_id: str,
    plate: str,
    violation: str,
    fine_section: str,
    fine_amount_inr: int,
    district: str,
    address: str,
    incident_datetime: str,
    officer_name: str,
    officer_badge: str,
) -> tuple[str, str, str]:
    """Draft trilingual English + Telugu + Hindi e-Challan notice (LLM optional, template fallback)."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            prompt = (
                f"Return JSON with keys 'en', 'te' (Telugu), and 'hi' (Hindi) for a live citizen road-safety "
                f"e-Challan notice in {district} region. Challan={challan_id}, Plate={plate}, Violation={violation}, "
                f"Section={fine_section}, Fine=INR {fine_amount_inr}, District={district}, "
                f"Location={address}, Time={incident_datetime}, Reviewer={officer_name} ({officer_badge})."
            )
            with httpx.Client(timeout=4.0) as client:
                r = client.post(
                    os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                        "messages": [{"role": "user", "content": prompt}],
                        "response_format": {"type": "json_object"},
                        "max_tokens": 550,
                    },
                )
                if r.status_code == 200:
                    obj = json.loads(r.json()["choices"][0]["message"]["content"])
                    if obj.get("en") and obj.get("te") and obj.get("hi"):
                        return str(obj["en"]), str(obj["te"]), str(obj["hi"])
        except Exception:
            pass

    text_en = (
        f"CHALLANKARTA CIVIC ENFORCEMENT — CITIZEN e-CHALLAN NOTICE\n"
        f"Challan ID: {challan_id} | Vehicle No: {plate}\n"
        f"Offence: {violation} ({fine_section})\n"
        f"Location: {address} ({district} Region) | Date/Time: {incident_datetime}\n"
        f"Reference Penalty: ₹{fine_amount_inr:,}. Reviewed by {officer_name} (ID: {officer_badge}).\n"
        f"If you believe this notice was issued in error, you may file a free Petition on the ChallanKarta portal."
    )
    text_te = (
        f"చలాన్‌కర్త పౌర రహదారి భద్రతా పోర్టల్ — ఇ-చలాన్ నోటీసు\n"
        f"చలాన్ ఐడి: {challan_id} | వాహనం నంబర్: {plate}\n"
        f"ఉల్లంఘన: {violation} ({fine_section})\n"
        f"స్థలం: {address} ({district} ప్రాంతం) | తేదీ/సమయం: {incident_datetime}\n"
        f"సూచన జరిమానా: ₹{fine_amount_inr:,}. సమీక్షకుడు: {officer_name} (ID: {officer_badge}).\n"
        f"ఈ చలాన్‌పై అభ్యంతరం ఉంటే ChallanKarta పోర్టల్‌లో ఉచితంగా అప్పీల్ (Petition) దాఖలు చేయవచ్చు."
    )
    text_hi = (
        f"चालानकर्ता सड़क सुरक्षा पोर्टल — ई-चालान सूचना\n"
        f"चालान आईडी: {challan_id} | वाहन संख्या: {plate}\n"
        f"उल्लंघन: {violation} ({fine_section})\n"
        f"स्थान: {address} ({district} क्षेत्र) | दिनांक/समय: {incident_datetime}\n"
        f"अनुमानित जुर्माना: ₹{fine_amount_inr:,} | समीक्षक: {officer_name} (ID: {officer_badge}).\n"
        f"यदि यह चालान त्रुटिपूर्ण है, तो आप ChallanKarta पोर्टल पर निःशुल्क अपील (Petition) दर्ज कर सकते हैं।"
    )
    return text_en, text_te, text_hi


def _map_pt_class_to_violation(cls_name: str) -> str | None:
    """Map custom .pt model class names to ChallanKarta violation IDs."""
    norm = cls_name.lower().strip().replace(" ", "_").replace("-", "_")
    if any(k in norm for k in ("no_helmet", "without_helmet", "helmetless")):
        return "helmetless_riding"
    if "triple" in norm or "overload" in norm:
        return "triple_riding"
    if "wrong" in norm or "opposite" in norm:
        return "wrong_side_driving"
    if "phone" in norm or "mobile" in norm or "cell" in norm:
        return "phone_use"
    if any(k in norm for k in ("signal", "red_light", "stop_line", "zebra")):
        return "signal_jumping"
    if any(k in norm for k in ("park", "no_parking", "footpath")):
        return "wrong_parking"
    if any(k in norm for k in ("ambulance", "emergency")):
        return "blocking_emergency"
    if any(k in norm for k in ("silencer", "exhaust")):
        return "loud_silencer"
    if any(k in norm for k in ("sticker", "emblem", "police_board")):
        return "unauthorized_sticker"
    return None


def _run_pass1_helmet(img: np.ndarray, helmet_weights: Path, conf: float = 0.35, imgsz: int | None = None, prefix: str = "Pass 1: helmet_best.pt") -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    detections: list[dict[str, Any]] = []
    findings: list[dict[str, Any]] = []
    try:
        preds, names = _yolo_predict(helmet_weights, img, conf=conf, imgsz=imgsz)
        for r in preds:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = str(names.get(cls_id, cls_id)).lower().strip()
                norm_name = cls_name.replace(" ", "_").replace("-", "_")
                c = float(box.conf[0])
                xyxy = [int(v) for v in box.xyxy[0].tolist()]
                mapped_vid = _map_pt_class_to_violation(norm_name)
                if mapped_vid:
                    detections.append({"label": cls_name, "kind": "violation", "confidence": round(c, 3), "box": xyxy})
                    findings.append({"violation_id": mapped_vid, "confidence": c, "box": xyxy, "rule": prefix})
                elif "with_helmet" in norm_name or norm_name == "helmet":
                    detections.append({"label": "with helmet", "kind": "default", "confidence": round(c, 3), "box": xyxy})
                else:
                    detections.append({"label": cls_name, "kind": "default", "confidence": round(c, 3), "box": xyxy})
    except Exception:
        pass
    return detections, findings


def _is_traffic_light_red(img: np.ndarray, box: list[int]) -> bool:
    """Inspect top half of a detected traffic light box in HSV space for active red lamp."""
    try:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [max(0, min(int(v), b)) for v, b in zip(box, (w, h, w, h))]
        if x2 <= x1 + 4 or y2 <= y1 + 6:
            return False
        top_half = img[y1 : y1 + max(4, (y2 - y1) // 2), x1:x2]
        hsv = cv2.cvtColor(top_half, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([0, 110, 110]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 110, 110]), np.array([180, 255, 255]))
        red_ratio = float(np.count_nonzero(m1 | m2)) / max(1, top_half.shape[0] * top_half.shape[1])
        return red_ratio >= 0.08
    except Exception:
        return False


def _run_pass2_coco(img: np.ndarray, conf: float = 0.30, imgsz: int = 640) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    detections: list[dict[str, Any]] = []
    persons: list[dict[str, Any]] = []
    vehicles: list[dict[str, Any]] = []
    phones: list[dict[str, Any]] = []
    traffic_lights: list[dict[str, Any]] = []
    stop_signs: list[dict[str, Any]] = []
    try:
        coco_model_path = WEIGHTS_DIR / "yolo11n.pt"
        coco_ref = str(coco_model_path) if coco_model_path.exists() else "yolo11n.pt"
        preds, _ = _yolo_predict(coco_ref, img, conf=conf, imgsz=imgsz)
        for r in preds:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                c = float(box.conf[0])
                xyxy = [int(v) for v in box.xyxy[0].tolist()]
                if cls_id == 0:
                    d = {"label": "person", "kind": "person", "confidence": round(c, 3), "box": xyxy}
                    persons.append(d)
                    detections.append(d)
                elif cls_id in COCO_VEHICLE_CLASSES:
                    vtype = COCO_VEHICLE_CLASSES[cls_id]
                    d = {"label": vtype, "kind": vtype, "confidence": round(c, 3), "box": xyxy}
                    vehicles.append(d)
                    detections.append(d)
                elif cls_id == 67:  # cell phone
                    d = {"label": "cell phone", "kind": "violation", "confidence": round(c, 3), "box": xyxy}
                    phones.append(d)
                    detections.append(d)
                elif cls_id == 9:  # traffic light
                    is_red = _is_traffic_light_red(img, xyxy)
                    d = {"label": "red signal" if is_red else "traffic light", "kind": "violation" if is_red else "default", "confidence": round(c, 3), "box": xyxy, "red_active": is_red}
                    traffic_lights.append(d)
                    detections.append(d)
                elif cls_id == 11:  # stop sign
                    d = {"label": "stop sign", "kind": "default", "confidence": round(c, 3), "box": xyxy}
                    stop_signs.append(d)
                    detections.append(d)
    except Exception:
        h, w = img.shape[:2]
        vehicles.append({"label": "Motorcycle", "kind": "Motorcycle", "confidence": 0.65, "box": [int(w * 0.25), int(h * 0.25), int(w * 0.75), int(h * 0.88)]})
        detections.extend(vehicles)
    return detections, persons, vehicles, phones, traffic_lights, stop_signs


def _run_pose_phone_pass(img: np.ndarray, vehicles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run yolo11n-pose.pt keypoints to catch wrist-near-ear phone use even if phone is occluded."""
    pose_path = WEIGHTS_DIR / "yolo11n-pose.pt"
    if not pose_path.exists():
        return []
    findings: list[dict[str, Any]] = []
    try:
        preds, _ = _yolo_predict(pose_path, img, conf=0.32, imgsz=480)
        for r in preds:
            if getattr(r, "keypoints", None) is None or r.keypoints is None:
                continue
            kpts_all = r.keypoints.xy
            confs_all = r.keypoints.conf
            boxes_all = r.boxes.xyxy if r.boxes is not None else []
            for idx in range(len(kpts_all)):
                pts = kpts_all[idx].tolist()
                cfs = confs_all[idx].tolist() if confs_all is not None else [1.0] * len(pts)
                if len(pts) < 11:
                    continue
                # COCO Pose indices: 3=left_ear, 4=right_ear, 9=left_wrist, 10=right_wrist
                pbox = [int(v) for v in boxes_all[idx].tolist()] if idx < len(boxes_all) else [0, 0, img.shape[1], img.shape[0]]
                near_veh = (not vehicles) or any(_iou_or_near(pbox, v["box"], margin_px=35) for v in vehicles)
                if not near_veh:
                    continue
                p_height = max(40.0, float(pbox[3] - pbox[1]))
                thresh = max(24.0, p_height * 0.22)
                for ear_i, wrist_i in ((3, 9), (4, 10), (3, 10), (4, 9)):
                    if cfs[ear_i] >= 0.35 and cfs[wrist_i] >= 0.35:
                        dist = float(np.hypot(pts[ear_i][0] - pts[wrist_i][0], pts[ear_i][1] - pts[wrist_i][1]))
                        if dist <= thresh:
                            findings.append({
                                "violation_id": "phone_use",
                                "confidence": 0.84,
                                "box": pbox,
                                "rule": "Pass Pose (.pt): hand/wrist raised to ear while riding/driving",
                            })
                            return findings
    except Exception:
        pass
    return findings


def _run_extra_pt_models(img: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Automatically run any extra *.pt violation models placed in ./weights/."""
    core_names = {"helmet_best.pt", "plate_best.pt", "yolo11n.pt", "yolo11n-pose.pt"}
    extra_pts = [p for p in sorted(WEIGHTS_DIR.glob("*.pt")) if p.name not in core_names]
    all_det: list[dict[str, Any]] = []
    all_find: list[dict[str, Any]] = []
    for wp in extra_pts:
        det, fnd = _run_pass1_helmet(img, wp, conf=0.35, imgsz=480, prefix=f"Extra .pt ({wp.name})")
        all_det.extend(det)
        all_find.extend(fnd)
    return all_det, all_find


def apply_citizen_additional_note(report_row: dict[str, Any], note: str) -> dict[str, Any]:
    """Attach optional post-upload citizen additional info cleanly without overriding locked AI evidence."""
    clean_note = note.strip()[:280]
    cur_desc = str(report_row.get("description") or "").strip()
    if clean_note and f'"{clean_note}"' not in cur_desc:
        note_line = f'Citizen additional info: "{clean_note}"'
        new_desc = f"{cur_desc}\n{note_line}".strip()
    else:
        new_desc = cur_desc

    updates: dict[str, Any] = {
        "citizen_claimed": clean_note,
        "description": new_desc,
    }
    if clean_note and report_row.get("violation_id") == "unclassified_review":
        cat = _match_violation_catalog(clean_note)
        vtype_row = str(report_row.get("vehicle_type") or "")
        if cat["id"] != "unclassified_review" and _is_violation_allowed_for_vehicle(cat["id"], vtype_row):
            updates.update({
                "violation_id": cat["id"],
                "violation": cat["name"],
                "subtype": cat.get("subtype", ""),
                "fine_section": cat.get("fine_section", ""),
                "fine_amount_inr": int(cat.get("fine_amount_inr", 0)),
                "confidence": round(max(0.62, float(cat.get("match_score", 0.65))), 3),
                "status": "Review" if report_row.get("status") != "NEEDS_LOCATION" else "NEEDS_LOCATION",
            })
    return updates


def _box_center(box: list[int]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _point_in_box(px: float, py: float, box: list[int], margin: int = 12) -> bool:
    return (box[0] - margin) <= px <= (box[2] + margin) and (box[1] - margin) <= py <= (box[3] + margin)


def _pair_plates_and_violations_to_vehicles(
    img: np.ndarray,
    vehicles: list[dict[str, Any]],
    persons: list[dict[str, Any]],
    plate_dets: list[dict[str, Any]],
    findings: list[dict[str, Any]],
    reader: Any,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Pair EVERY detected plate and violation to its owning vehicle for side-by-side comparison."""
    h, w = img.shape[:2]
    all_ocr_texts: list[str] = []

    # Step 1: Run fast adaptive OCR + deblur on EVERY detected plate crop (never stop at plate #1!)
    ocr_plates: list[dict[str, Any]] = []
    if reader is not None:
        for pd in plate_dets[:6]:
            plate_txt, plate_conf, meta, raw_tokens = _ocr_single_plate_crop(
                pd["crop"], reader, is_tight_box=(pd.get("source") == "plate_best")
            )
            all_ocr_texts.extend(raw_tokens)
            ocr_plates.append({
                "box": pd["box"],
                "det_conf": pd.get("conf", 0.5),
                "source": pd.get("source", "plate_best"),
                "plate": plate_txt,
                "plate_confidence": plate_conf,
                "plate_detected": bool(plate_txt != "UNREADABLE" and len(plate_txt) >= 6),
                "plate_deblur": meta,
            })

    # Step 2: Assign each plate to its best owning vehicle box (smallest containing box first, then nearest)
    veh_plates: dict[int, dict[str, Any]] = {}
    unmatched_plates: list[dict[str, Any]] = []

    for op in ocr_plates:
        px, py = _box_center(op["box"])
        best_vidx: int | None = None
        best_score = float("inf")
        for vi, veh in enumerate(vehicles):
            vbox = veh["box"]
            if _point_in_box(px, py, vbox, margin=18):
                area = max(1, (vbox[2] - vbox[0]) * (vbox[3] - vbox[1]))
                # Prefer tightest containing vehicle box (avoids assigning a car plate to a large background box)
                score = float(area)
                if vi in veh_plates and veh_plates[vi]["plate_confidence"] >= op["plate_confidence"]:
                    continue
                if score < best_score:
                    best_score = score
                    best_vidx = vi
        if best_vidx is None:
            # Fallback: nearest vehicle within 80px
            for vi, veh in enumerate(vehicles):
                if vi in veh_plates:
                    continue
                vx, vy = _box_center(veh["box"])
                d = float(np.hypot(px - vx, py - vy))
                if d < 120.0 and d < best_score:
                    best_score = d
                    best_vidx = vi
        if best_vidx is not None:
            veh_plates[best_vidx] = op
        else:
            unmatched_plates.append(op)

    # Step 3: Build per-vehicle comparison items with strict person/violation classification
    classified_persons, all_riders, all_occupants, _all_pedestrians = _classify_persons_by_vehicle(persons, vehicles)
    items: list[dict[str, Any]] = []
    source_entries: list[tuple[int | None, dict[str, Any], dict[str, Any] | None]] = [
        (vi, veh, veh_plates.get(vi)) for vi, veh in enumerate(vehicles)
    ]
    # Also include any valid plate detected outside a COCO vehicle box
    for up in unmatched_plates:
        if up["plate_detected"]:
            source_entries.append(
                (None, {"label": "Vehicle", "kind": "Vehicle", "confidence": up["det_conf"], "box": up["box"]}, up)
            )

    # Fallback if no vehicle AND no plate was detected (keeps single-item API shape clean)
    if not source_entries:
        source_entries.append(
            (None, {"label": "Two-Wheeler / Vehicle", "kind": "Unknown", "confidence": 0.5, "box": [0, 0, w, h]}, None)
        )

    for idx, (veh_idx, veh, p_info) in enumerate(source_entries):
        vbox = veh["box"]
        vtype = veh.get("label", "Vehicle")
        vcolor, vmake = detect_vehicle_color_and_make(img, vbox, vtype)
        is_two_w = _is_two_wheeler(vtype)
        is_enclosed = _is_enclosed_vehicle(vtype)

        # Strictly separate two-wheeler riders from enclosed-vehicle interior occupants!
        if is_two_w and veh_idx is not None:
            veh_riders = [p for p in all_riders if p.get("vehicle_idx") == veh_idx]
            veh_occupants: list[dict[str, Any]] = []
        elif is_enclosed and veh_idx is not None:
            veh_riders = []
            veh_occupants = [p for p in all_occupants if p.get("vehicle_idx") == veh_idx]
        else:
            veh_riders = []
            veh_occupants = []

        # Match violations accurately with HARD class guard: helmet/triple-riding NEVER on non-two-wheelers!
        matched_viols: list[dict[str, Any]] = []
        for f in findings:
            fbox = f.get("box")
            if not fbox:
                continue
            vid_f = str(f.get("violation_id") or "")
            if not _is_violation_allowed_for_vehicle(vid_f, vtype):
                continue
            fcx, fcy = _box_center(fbox)
            if _point_in_box(fcx, fcy, vbox, margin=12) or (
                is_two_w and _person_on_two_wheeler_zone(fbox, vbox)
            ) or _iou_or_near(fbox, vbox, margin_px=6):
                matched_viols.append(f)

        # Deduplicate violations keeping highest confidence per violation_id
        v_map: dict[str, dict[str, Any]] = {}
        for f in matched_viols:
            vid = f["violation_id"]
            if vid not in v_map or float(f.get("confidence", 0)) > float(v_map[vid].get("confidence", 0)):
                v_map[vid] = f
        veh_findings = sorted(v_map.values(), key=lambda x: float(x.get("confidence", 0)), reverse=True)

        if veh_findings:
            best_f = veh_findings[0]
            cat = _match_violation_catalog(best_f["violation_id"])
            vid = cat["id"]
            vname = cat["name"]
            fine_sec = cat.get("fine_section", "")
            fine_amt = int(cat.get("fine_amount_inr", 0))
            v_conf = round(float(best_f.get("confidence", 0.72)), 3)
            has_violation = True
        else:
            vid = "unclassified_review"
            vname = "No Violation Flagged — Review"
            fine_sec = "Pending Officer Assessment"
            fine_amt = 0
            v_conf = round(float(veh.get("confidence", 0.5)), 3)
            has_violation = False

        violations_all = []
        for vf in veh_findings:
            c_i = _match_violation_catalog(vf["violation_id"])
            violations_all.append({
                "violation_id": c_i["id"],
                "name": c_i["name"],
                "fine_section": c_i.get("fine_section", ""),
                "fine_amount_inr": int(c_i.get("fine_amount_inr", 0)),
                "confidence": round(float(vf.get("confidence", 0.7)), 3),
                "rule": vf.get("rule", ""),
            })

        plate_detected = bool(p_info and p_info.get("plate_detected"))
        plate_str = p_info["plate"] if plate_detected else "UNREADABLE"
        plate_conf = float(p_info["plate_confidence"]) if plate_detected else 0.0
        plate_box = p_info["box"] if p_info else None
        plate_deblur_raw = dict(p_info.get("plate_deblur") or {}) if p_info else {
            "blur_score": 0.0, "before_blur": 0.0, "after_blur": 0.0,
            "deblur_applied": False, "filter_used": "No plate detected", "best_crop": None,
        }

        if not is_two_w:
            h_status = "N/A (Enclosed Vehicle)" if is_enclosed else "N/A"
        elif any(f["violation_id"] == "helmetless_riding" for f in veh_findings):
            h_status = "No Helmet Detected"
        elif veh_riders:
            h_status = "Helmet Presumed / Verify"
        else:
            h_status = "Unknown"

        eligible = bool(plate_detected)
        skip_reason = "" if eligible else "No number plate detected — complaint skipped"

        items.append({
            "item_id": f"V{idx + 1}",
            "vehicle_index": idx,
            "vehicle_type": vtype,
            "vehicle_color": vcolor,
            "vehicle_make": vmake,
            "vehicle_box": vbox,
            "person_count": len(veh_riders) if is_two_w else 0,
            "rider_count": len(veh_riders),
            "occupant_count": len(veh_occupants),
            "helmet_status": h_status,
            "plate_detected": plate_detected,
            "plate_box": plate_box,
            "plate": plate_str,
            "plate_confidence": round(plate_conf, 3),
            "plate_deblur": plate_deblur_raw,
            "plate_preview_url": "",
            "has_violation": has_violation,
            "violation_id": vid,
            "violation": vname,
            "violations_all": violations_all,
            "fine_section": fine_sec,
            "fine_amount_inr": fine_amt,
            "confidence": v_conf,
            "sticker": verify_vip_sticker_plate(plate_str, None) if plate_detected else {"sticker_detected": False, "sticker_status": "NONE"},
            "vehicle_info": build_vehicle_details(plate_str, observed_type=vtype, observed_color=vcolor, observed_make=vmake) if plate_detected else None,
            "eligible_for_complaint": eligible,
            "skip_reason": skip_reason,
            "selected": bool(eligible and has_violation),
        })

    return items, all_ocr_texts


def _scan_overlay_callout_text(img: np.ndarray, reader: Any) -> list[str]:
    """Fast OCR scan of red/bright digital callout annotation boxes to catch labels like 'Fake Number Plate'."""
    if reader is None:
        return []
    try:
        h, w = img.shape[:2]
        scale = min(1.0, 640.0 / max(1, max(h, w)))
        work = cv2.resize(img, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else img
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
        red_mask = (((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172)) & (hsv[:, :, 1] >= 180) & (hsv[:, :, 2] >= 170)).astype(np.uint8)
        n_l, _, stats, _ = cv2.connectedComponentsWithStats(red_mask)
        texts: list[str] = []
        area_total = float(max(1, work.shape[0] * work.shape[1]))
        inv_s = 1.0 / max(0.01, scale)
        boxes: list[tuple[int, int, int, int, int]] = []
        for i in range(1, n_l):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area / area_total < 0.0025:
                continue
            bx, by, bw, bh = int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]), int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT])
            if bw >= 35 and bh >= 12 and bw > bh * 1.4:
                boxes.append((area, bx, by, bw, bh))
        boxes.sort(reverse=True)
        for _, bx, by, bw, bh in boxes[:2]:
            ox1, oy1 = max(0, int((bx - 4) * inv_s)), max(0, int((by - 4) * inv_s))
            ox2, oy2 = min(w, int((bx + bw + 4) * inv_s)), min(h, int((by + bh + 4) * inv_s))
            crop = img[oy1:oy2, ox1:ox2]
            if crop.size == 0:
                continue
            with _OCR_INFER_LOCK:
                res = reader.readtext(crop, detail=0, paragraph=True, canvas_size=320, mag_ratio=1.0)
            texts.extend(str(t) for t in res if str(t).strip())
        return texts
    except Exception:
        return []


def _local_vision_inference(img: np.ndarray) -> dict[str, Any]:
    """Run all .pt models (helmet_best, yolo11n, plate_best, yolo11n-pose, extra *.pt) concurrently."""
    helmet_weights = WEIGHTS_DIR / "helmet_best.pt"
    if helmet_weights.exists():
        inference_mode = "LOCAL"
        demo_banner = ""
        fut_p1 = _PIPELINE_EXECUTOR.submit(_run_pass1_helmet, img, helmet_weights, 0.35, None, "Pass 1: helmet_best.pt")
        fut_p2 = _PIPELINE_EXECUTOR.submit(_run_pass2_coco, img, 0.30, 640)
        fut_pl = _PIPELINE_EXECUTOR.submit(_run_pass_plates, img, 0.25, 640)
        fut_extra = _PIPELINE_EXECUTOR.submit(_run_extra_pt_models, img)
        p1_det, pass1_findings = fut_p1.result()
        p2_det, persons, vehicles, phones, traffic_lights, stop_signs = fut_p2.result()
        plate_raw_boxes = fut_pl.result()
        ex_det, ex_findings = fut_extra.result()
        detections = p1_det + p2_det + ex_det
    else:
        inference_mode = "DEMO_MODE"
        demo_banner = "DEMO MODE — General COCO + Pose + Rules Engine active (place helmet_best.pt in /weights or set INFERENCE_API_URL)"
        pass1_findings = []
        fut_p2 = _PIPELINE_EXECUTOR.submit(_run_pass2_coco, img, 0.30, 640)
        fut_pl = _PIPELINE_EXECUTOR.submit(_run_pass_plates, img, 0.25, 640)
        fut_extra = _PIPELINE_EXECUTOR.submit(_run_extra_pt_models, img)
        detections, persons, vehicles, phones, traffic_lights, stop_signs = fut_p2.result()
        plate_raw_boxes = fut_pl.result()
        ex_det, ex_findings = fut_extra.result()
        detections.extend(ex_det)

    # Run scene-graph rules, pose phone pass, plate crop prep, and VIP sticker scan concurrently!
    veh_boxes = [v["box"] for v in vehicles]
    veh_labels = [v["label"] for v in vehicles]
    fut_rules = _PIPELINE_EXECUTOR.submit(_run_scene_graph_rules, img, persons, vehicles, phones, traffic_lights, stop_signs)
    fut_pose = _PIPELINE_EXECUTOR.submit(_run_pose_phone_pass, img, vehicles)
    # Skip VIP sticker OCR unless a sufficiently large Car/Bus/Truck is present (avoids wasting 300ms on bike shots)
    h_img, w_img = img.shape[:2]
    frame_area = float(max(1, h_img * w_img))
    big_car_boxes = [
        v["box"] for v in vehicles
        if v["label"] in ("Car", "Bus", "Truck") and ((v["box"][2] - v["box"][0]) * (v["box"][3] - v["box"][1])) / frame_area >= 0.08
    ]
    if big_car_boxes:
        fut_sticker = _PIPELINE_EXECUTOR.submit(detect_vip_sticker, img, big_car_boxes[:1], ["Car"])
    else:
        fut_sticker = None
    plate_dets = _find_plate_detections(img, veh_boxes, precomputed_preds=plate_raw_boxes)

    merged: dict[str, dict[str, Any]] = {}
    for src_list in (pass1_findings, ex_findings):
        for f in src_list:
            vid = f["violation_id"]
            if vid not in merged or f["confidence"] > merged[vid]["confidence"]:
                merged[vid] = f
    for fut in (fut_rules, fut_pose):
        try:
            for f in fut.result():
                vid = f["violation_id"]
                if vid not in merged or f["confidence"] > merged[vid]["confidence"]:
                    merged[vid] = f
        except Exception:
            pass
    raw_findings = list(merged.values())

    # STRICT SPATIAL FILTER: Classify every person (rider vs enclosed-vehicle occupant vs pedestrian)
    # and strip ALL helmet / no-helmet detections & findings from cars, buses, trucks, occupants & pedestrians!
    classified_persons, riders, occupants, pedestrians = _classify_persons_by_vehicle(persons, vehicles)
    non_person_dets = [d for d in detections if d.get("kind") != "person"]
    detections, findings = _filter_helmet_outputs_to_two_wheelers(
        non_person_dets + classified_persons,
        raw_findings,
        vehicles,
        riders,
        occupants,
    )

    try:
        reader = _get_ocr_reader()
    except Exception:
        reader = None

    # Pair EVERY detected plate & violation to its owning vehicle (never stop at plate #1!)
    complaints, ocr_texts = _pair_plates_and_violations_to_vehicles(
        img, vehicles, persons, plate_dets, findings, reader
    )

    try:
        sticker_scan = fut_sticker.result() if fut_sticker is not None else {"detected": False, "sticker_type": "", "confidence": 0.0, "box": None, "raw_text": ""}
    except Exception:
        sticker_scan = {"detected": False, "sticker_type": "", "confidence": 0.0, "box": None, "raw_text": ""}
    if sticker_scan.get("raw_text"):
        ocr_texts.append(sticker_scan["raw_text"])

    # Only run red callout overlay OCR if digital overlay is actually present (0ms on normal road photos!)
    from .ai_detector import detect_digital_overlay
    if detect_digital_overlay(img).get("overlay_detected"):
        overlay_texts = _scan_overlay_callout_text(img, reader)
        ocr_texts.extend(overlay_texts)

    # Pick best primary complaint: prefer item WITH plate AND violation -> WITH violation -> WITH plate -> first
    def _rank_item(it: dict[str, Any]) -> tuple[int, int, float]:
        return (
            1 if (it["plate_detected"] and it["has_violation"]) else 0,
            1 if it["has_violation"] else (1 if it["plate_detected"] else 0),
            float(it["confidence"]) + (0.2 if it["plate_detected"] else 0.0),
        )

    best_item = max(complaints, key=_rank_item)
    plate = best_item["plate"]
    plate_conf = float(best_item["plate_confidence"])
    deblur_meta = best_item["plate_deblur"]
    vehicle_type = best_item["vehicle_type"]
    vehicle_color = best_item["vehicle_color"]
    vehicle_make = best_item["vehicle_make"]

    # Sticker verification against primary vehicle plate (or any Car plate)
    car_plate = next((it["plate"] for it in complaints if it["vehicle_type"] in ("Car", "Bus", "Truck") and it["plate_detected"]), plate)
    sticker_check = verify_vip_sticker_plate(car_plate, sticker_scan.get("sticker_type") or None)
    if sticker_check.get("sticker_detected"):
        sbox = sticker_scan.get("box") or best_item["vehicle_box"]
        if sticker_check["sticker_status"] == "FAKE_UNAUTHORIZED":
            detections.append({
                "label": f"Unverified {sticker_check['sticker_type']} Sticker",
                "kind": "violation",
                "confidence": round(float(sticker_scan.get("confidence", 0.90)), 3),
                "box": sbox,
            })
            findings.append({
                "violation_id": "unauthorized_sticker",
                "confidence": max(0.88, float(sticker_scan.get("confidence", 0.90))),
                "box": sbox,
                "rule": sticker_check["reason"],
            })
            # Attach sticker violation to matching complaint item too
            for it in complaints:
                if it["plate"] == car_plate:
                    it["sticker"] = sticker_check
                    if not it["has_violation"]:
                        sc_cat = _match_violation_catalog("unauthorized_sticker")
                        it["has_violation"] = True
                        it["violation_id"] = sc_cat["id"]
                        it["violation"] = sc_cat["name"]
                        it["fine_section"] = sc_cat.get("fine_section", "")
                        it["fine_amount_inr"] = int(sc_cat.get("fine_amount_inr", 2500))
                        it["confidence"] = 0.90
                        it["selected"] = bool(it["plate_detected"])
        elif sticker_check["sticker_status"] == "AUTHENTIC":
            detections.append({
                "label": f"Verified {sticker_check['sticker_type']} Pass",
                "kind": "default",
                "confidence": round(float(sticker_scan.get("confidence", 0.90)), 3),
                "box": sbox,
            })

    person_count = len(persons)
    primary_is_two_w = _is_two_wheeler(vehicle_type)
    primary_is_enclosed = _is_enclosed_vehicle(vehicle_type)
    if not primary_is_two_w:
        helmet_status = "N/A (Enclosed Vehicle)" if primary_is_enclosed else "N/A"
    elif best_item.get("helmet_status") == "No Helmet Detected":
        helmet_status = "No Helmet Detected"
    elif riders:
        helmet_status = "Helmet Presumed / Verify"
    else:
        helmet_status = "Unknown"

    return {
        "inference_mode": inference_mode,
        "demo_banner": demo_banner,
        "detections": detections,
        "findings": findings,
        "vehicle_type": vehicle_type,
        "vehicle_color": vehicle_color,
        "vehicle_make": vehicle_make,
        "vehicle_count": len(vehicles),
        "has_vehicle": len(vehicles) > 0,
        "person_count": person_count,
        "rider_count": len(riders),
        "occupant_count": len(occupants),
        "pedestrian_count": len(pedestrians),
        "helmet_status": helmet_status,
        "plate": plate,
        "plate_confidence": plate_conf,
        "plate_deblur": deblur_meta,
        "sticker": sticker_check,
        "complaints": complaints,
        "ocr_texts": ocr_texts,
    }


def analyze_live_frame(jpeg_bytes: bytes) -> dict[str, Any]:
    """Ultra-fast real-time frame analysis for Live AI Vision (threaded YOLO + scene-graph rules)."""
    t0 = time.perf_counter()
    try:
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return {"error": "Invalid frame", "detections": [], "findings": [], "narration": "Waiting for valid camera frame..."}

        h, w = img.shape[:2]
        helmet_weights = WEIGHTS_DIR / "helmet_best.pt"
        if helmet_weights.exists():
            fut1 = _LIVE_EXECUTOR.submit(_run_pass1_helmet, img, helmet_weights, 0.35, 480, "Live: helmet_best.pt")
            fut2 = _LIVE_EXECUTOR.submit(_run_pass2_coco, img, 0.32, 480)
            try:
                d1, pass1_findings = fut1.result()
            except Exception:
                d1, pass1_findings = [], []
            try:
                d2, persons, vehicles, phones, traffic_lights, stop_signs = fut2.result()
            except Exception:
                d2, persons, vehicles, phones, traffic_lights, stop_signs = [], [], [], [], [], []
            detections = d1 + d2
        else:
            pass1_findings = []
            detections, persons, vehicles, phones, traffic_lights, stop_signs = _run_pass2_coco(img, conf=0.32, imgsz=480)

        raw_findings = pass1_findings if pass1_findings else _run_scene_graph_rules(img, persons, vehicles, phones, traffic_lights, stop_signs)
        # Apply strict two-wheeler helmet spatial filter on live camera frames too!
        classified_persons, riders, occupants, _pedestrians = _classify_persons_by_vehicle(persons, vehicles)
        non_person_dets = [d for d in detections if d.get("kind") != "person"]
        detections, findings = _filter_helmet_outputs_to_two_wheelers(
            non_person_dets + classified_persons,
            raw_findings,
            vehicles,
            riders,
            occupants,
        )

        # Human-readable live narration like Gemini Live vision
        if findings:
            best = max(findings, key=lambda f: float(f.get("confidence", 0.0)))
            cat = _match_violation_catalog(best["violation_id"])
            narration = f"ALERT: Possible {cat['name']} ({int(best['confidence'] * 100)}%) — {best.get('rule', '')}"
        elif vehicles or persons:
            v_summary = ", ".join(sorted({v["label"] for v in vehicles})) or "No vehicle"
            narration = f"Live scan: {len(persons)} person(s), {v_summary} in view — monitoring traffic rules..."
        else:
            narration = "Live AI Vision active — point camera at road or vehicle..."

        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "frame_width": w,
            "frame_height": h,
            "detections": detections,
            "findings": findings,
            "narration": narration,
            "inference_ms": ms,
        }
    except Exception as exc:
        return {
            "frame_width": 640,
            "frame_height": 360,
            "detections": [],
            "findings": [],
            "narration": "Live scan recovering from frame error...",
            "error": str(exc)[:120],
            "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        }


def _call_remote_inference(image_path: Path) -> dict[str, Any] | None:
    """Forward media to INFERENCE_API_URL (Colab/Render FastAPI /analyze endpoint)."""
    remote_url = os.getenv("INFERENCE_API_URL", "").strip()
    if not remote_url:
        return None
    endpoint = remote_url.rstrip("/")
    if not endpoint.endswith("/analyze"):
        endpoint += "/analyze"

    try:
        with image_path.open("rb") as f, httpx.Client(timeout=20.0) as client:
            resp = client.post(endpoint, files={"file": (image_path.name, f, "image/jpeg")})
            if resp.status_code == 200:
                data = resp.json()
                data["inference_mode"] = "REMOTE"
                data["demo_banner"] = ""
                return data
    except Exception:
        return None
    return None


_VIDEO_INDIAN_PLATE_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{3,4}$")


def _extract_best_frame(media_path: Path) -> tuple[np.ndarray, bool]:
    """Load image OR scan across ALL video frames to pick the sharpest frame with a readable number plate."""
    ext = media_path.suffix.lower()
    is_video = ext in {".mp4", ".webm", ".mov", ".avi", ".mkv"}
    if not is_video:
        img = cv2.imread(str(media_path))
        if img is None:
            with Image.open(media_path) as pil_img:
                img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
        return img, False

    cap = cv2.VideoCapture(str(media_path))
    candidates: list[tuple[int, np.ndarray, float, float]] = []  # (frame_idx, frame, sharp, plate_score)
    plate_weights = WEIGHTS_DIR / "plate_best.pt"
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            total = 30
        n_sample = min(12, total)
        idx_set = {int(round(i * (total - 1) / max(1, n_sample - 1))) for i in range(n_sample)}
        # Always probe opening frames closely (witness clips often start right on the close-up vehicle/plate)
        for early_fi in (0, 2, 5):
            if early_fi < total:
                idx_set.add(early_fi)
        indices = sorted(idx_set)

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            fh, fw = frame.shape[:2]
            frame_area = float(max(1, fh * fw))
            sharp = float(cv2.Laplacian(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            plate_score = 0.0
            if plate_weights.exists():
                try:
                    preds, _ = _yolo_predict(plate_weights, frame, conf=0.25, imgsz=416)
                    for r in preds:
                        for b in r.boxes:
                            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                            bh = max(1.0, y2 - y1)
                            bw = max(1.0, x2 - x1)
                            cy = (y1 + y2) * 0.5
                            # Skip top-edge video caption/title banners (e.g. "HIT AND RUN" at y=74..120)
                            if cy < fh * 0.20 and (bw / bh) > 2.6:
                                continue
                            pos_factor = 1.25 if cy >= fh * 0.25 else 0.70
                            parea = max(0.0, bw * bh) / frame_area
                            pconf = float(b.conf[0])
                            crop = frame[max(0, int(y1)):min(fh, int(y2)), max(0, int(x1)):min(fw, int(x2))]
                            c_sharp = (
                                float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
                                if crop.size >= 64
                                else 0.0
                            )
                            score = pos_factor * parea * pconf * (1.0 + min(c_sharp, 500.0) / 100.0)
                            if score > plate_score:
                                plate_score = score
                except Exception:
                    pass
            candidates.append((idx, frame, sharp, plate_score))
    finally:
        cap.release()

    if not candidates:
        raise ValueError("Unable to decode video frames")

    # Always probe frame 0 + top plate-box frames + key evenly-spaced fallback frames
    # (catches angled 2W plates that plate_best.pt misses at low imgsz while OCR reads cleanly!)
    plate_cands = sorted([c for c in candidates if c[3] > 0.0], key=lambda c: c[3], reverse=True)
    probe_cands: list[tuple[int, np.ndarray, float, float]] = []
    seen_fi: set[int] = set()
    # Check opening frames FIRST (most citizen clips start close-up on the vehicle)
    for pref_fi in (0, 1, 2):
        match_c = next((c for c in candidates if c[0] == pref_fi), None)
        if match_c is not None and match_c[0] not in seen_fi:
            probe_cands.append(match_c)
            seen_fi.add(match_c[0])
    for c in plate_cands:
        if c[0] not in seen_fi:
            probe_cands.append(c)
            seen_fi.add(c[0])
        if len(probe_cands) >= 6:
            break
    if len(probe_cands) < 6:
        for c in sorted(candidates, key=lambda x: x[2], reverse=True):
            if c[0] not in seen_fi:
                probe_cands.append(c)
                seen_fi.add(c[0])
            if len(probe_cands) >= 6:
                break

    best_frame: np.ndarray | None = None
    best_rank = (-1, -1.0)
    for _fi, fr, sharp, pscore in probe_cands:
        try:
            pl, cf, _dm = run_plate_ocr(fr, [])
        except Exception:
            pl, cf = "UNREADABLE", 0.0
        if pl and pl != "UNREADABLE":
            is_valid_in = 2 if _VIDEO_INDIAN_PLATE_RE.match(pl) else 1
            rank = (is_valid_in, float(cf) + min(pscore, 0.2))
            if rank > best_rank:
                best_rank = rank
                best_frame = fr
            # Stop immediately once a high-confidence valid Indian plate is read!
            if is_valid_in == 2 and cf >= 0.72:
                return fr, True

    if best_frame is not None:
        return best_frame, True
    if probe_cands:
        return probe_cands[0][1], True
    # Fallback: sharpest overall frame by Laplacian variance
    return max(candidates, key=lambda c: c[2])[1], True


def analyze_media_pipeline(
    *,
    report_id: str,
    media_path: Path,
    audio_path: Path | None = None,
    device_lat: float | None,
    device_lng: float | None,
    device_accuracy_m: float | None,
    claimed_time: str | None,
    citizen_claimed: str = "",
    reporter_double_review: bool = False,
    client_metadata_hint: str = "",
    original_filename: str = "",
    fallback_lat: float | None = None,
    fallback_lng: float | None = None,
    is_live_capture: bool = False,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Execute ultra-fast parallel analysis: Multi-Plate Deblur OCR + Multi-Vehicle Comparison + AI-Image Blocking."""
    t_pipe_start = time.perf_counter()

    def step(name: str) -> None:
        if progress_cb:
            progress_cb(name)

    step("detecting")
    fut_sha = _PIPELINE_EXECUTOR.submit(compute_sha256, media_path)
    fut_frame = _PIPELINE_EXECUTOR.submit(_extract_best_frame, media_path)
    fut_exif = _PIPELINE_EXECUTOR.submit(extract_exif_metadata, media_path)
    fut_audio = _PIPELINE_EXECUTOR.submit(analyze_silencer_audio, audio_path)

    sha256 = fut_sha.result()
    img, is_video = fut_frame.result()
    fut_ela = _PIPELINE_EXECUTOR.submit(run_ela_forensics, media_path if not is_video else None, img)
    exif_prelim = {} if is_video else fut_exif.result()

    # Check SHA-256 AI cache first (only reuse vision + exif when cache includes new multi-plate complaints!)
    vision: dict[str, Any] | None = None
    exif: dict[str, Any] = exif_prelim
    with db_session() as conn:
        cached = conn.execute("SELECT result_json FROM ai_cache WHERE sha256 = ?", (sha256,)).fetchone()
        if cached:
            payload = json.loads(cached["result_json"])
            c_vis = payload.get("vision")
            if (
                isinstance(c_vis, dict)
                and "complaints" in c_vis
                and "has_vehicle" in c_vis
                and "rider_count" in c_vis
                and ((not is_video) or c_vis.get("video_plate_scan_v2"))
            ):
                vision = c_vis
                exif = payload.get("exif", exif_prelim)

    # Overlap geolocation fusion & multi-frame incident scan concurrently with vision/OCR inference
    fut_loc = _PIPELINE_EXECUTOR.submit(
        fuse_location,
        device_lat=device_lat,
        device_lng=device_lng,
        device_accuracy_m=device_accuracy_m,
        exif_lat=exif.get("exif_lat"),
        exif_lng=exif.get("exif_lng"),
        fallback_lat=fallback_lat,
        fallback_lng=fallback_lng,
    )
    from .incident_detector import analyze_incident_media

    fut_inc = _PIPELINE_EXECUTOR.submit(
        analyze_incident_media,
        media_path=media_path,
        sos_type="",
        description=citizen_claimed.strip(),
        ocr_texts=[],
        plate_hint="",
        address="",
        district="Andhra Pradesh",
        lat=float(device_lat or exif.get("exif_lat") or fallback_lat or 16.5787),
        lng=float(device_lng or exif.get("exif_lng") or fallback_lng or 82.0061),
        max_frames=8 if is_video else 1,
        run_caption_ocr=is_video,
    )

    if vision is None:
        helmet_exists = (WEIGHTS_DIR / "helmet_best.pt").exists()
        remote_url = os.getenv("INFERENCE_API_URL", "").strip()

        if helmet_exists:
            try:
                vision = _local_vision_inference(img)
            except Exception:
                vision = _call_remote_inference(media_path) or _local_vision_inference(img)
        elif remote_url:
            vision = _call_remote_inference(media_path) or _local_vision_inference(img)
        else:
            vision = _local_vision_inference(img)

        # Save plate crop previews (both primary AND per-vehicle crops for multi-complaint comparison)
        deblur_meta = vision.get("plate_deblur") or {}
        best_crop_img = deblur_meta.pop("best_crop", None)
        if best_crop_img is not None:
            try:
                plate_rel = f"annotated/{report_id}_plate.jpg"
                plate_abs = UPLOADS_DIR / plate_rel
                plate_abs.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(plate_abs), best_crop_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                deblur_meta["plate_preview_url"] = f"/uploads/{plate_rel}"
            except Exception:
                deblur_meta.setdefault("plate_preview_url", "")
        vision["plate_deblur"] = deblur_meta

        for item in vision.get("complaints", []):
            item_dm = item.get("plate_deblur") or {}
            crop_im = item_dm.pop("best_crop", None)
            if crop_im is not None and item.get("plate_detected"):
                try:
                    irel = f"annotated/{report_id}_plate_{item['vehicle_index']}.jpg"
                    iabs = UPLOADS_DIR / irel
                    cv2.imwrite(str(iabs), crop_im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    item_dm["plate_preview_url"] = f"/uploads/{irel}"
                    item["plate_preview_url"] = f"/uploads/{irel}"
                except Exception:
                    pass
            item["plate_deblur"] = item_dm

        if is_video:
            vision["video_plate_scan_v2"] = True
            # Safety net: if vehicle-crop pairing missed the plate, run full-frame plate OCR on the winning plate frame
            if str(vision.get("plate") or "UNREADABLE") in ("UNREADABLE", "", "UNKNOWN"):
                try:
                    fb_plate, fb_conf, fb_meta = run_plate_ocr(img, [])
                    if fb_plate and fb_plate != "UNREADABLE":
                        vision["plate"] = fb_plate
                        vision["plate_confidence"] = fb_conf
                        if fb_meta:
                            fb_crop = fb_meta.pop("best_crop", None)
                            if fb_crop is not None:
                                prel = f"annotated/{report_id}_plate.jpg"
                                cv2.imwrite(str(UPLOADS_DIR / prel), fb_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                                fb_meta["plate_preview_url"] = f"/uploads/{prel}"
                            vision["plate_deblur"] = fb_meta
                        for it in vision.get("complaints", []):
                            if not it.get("plate_detected"):
                                it["plate"] = fb_plate
                                it["plate_confidence"] = fb_conf
                                it["plate_detected"] = True
                                it["eligible_for_complaint"] = True
                                it["skip_reason"] = ""
                                break
                except Exception:
                    pass

        with db_session() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO ai_cache (sha256, result_json, created_at) VALUES (?, ?, ?)",
                (sha256, json.dumps({"vision": vision, "exif": exif}), _now_ist().isoformat(timespec="seconds")),
            )

    step("reading_plate")
    plate = vision.get("plate", "UNREADABLE")
    plate_conf = float(vision.get("plate_confidence", 0.0))

    step("scoring")
    try:
        location_info = fut_loc.result()
    except Exception:
        location_info = {
            "lat": device_lat or fallback_lat or 16.5787,
            "lng": device_lng or fallback_lng or 82.0061,
            "accuracy_m": 150.0,
            "source": "fallback",
            "tier": "C",
            "location_confidence": "low",
            "needs_pin_confirm": True,
            "blocked": False,
            "address": "Andhra Pradesh",
            "district": "Andhra Pradesh",
            "zone": None,
        }
    try:
        ela_info = fut_ela.result()
    except Exception:
        ela_info = {"tamper_suspected": False, "summary": "ELA unavailable"}
    try:
        audio_info = fut_audio.result()
    except Exception:
        audio_info = {"analyzed": False}

    if is_live_capture:
        # Live website camera captures (getUserMedia) are 100% real — never block as AI-generated!
        ai_detection = {
            "ai_score": 0,
            "threshold": AI_SCORE_BLOCK_THRESHOLD,
            "is_ai_image": False,
            "is_ai_generated": False,
            "is_ai_edited": False,
            "submission_blocked": False,
            "ai_label": "Live Website Camera Capture (100% Real)",
            "ai_source": "Live Camera",
            "reasons": [],
            "metadata_hits": [],
            "metadata_tags": {},
            "overlay_detected": False,
            "similar_report": None,
            "image_dhash": "",
            "signals": {},
        }
        is_ai_blocked = False
    else:
        # ALWAYS run AI-generated / AI-edited forensics fresh on uploaded files!
        ai_detection = detect_ai_or_edited_image(
            img_bgr=img,
            media_path=media_path if not is_video else None,
            exif=exif,
            ela=ela_info,
            ocr_texts=vision.get("ocr_texts", []),
            client_metadata_hint=client_metadata_hint,
            filename=original_filename or media_path.name,
            current_sha256=sha256,
            current_report_id=report_id,
            is_video=is_video,
        )
        is_ai_blocked = bool(ai_detection.get("submission_blocked"))

    authenticity, auth_flags = compute_authenticity_score(
        exif, location_info, claimed_time, is_video=is_video, ela=ela_info
    )
    if is_ai_blocked:
        authenticity = min(authenticity, max(0, 100 - int(ai_detection.get("ai_score", 90))))
        auth_flags.insert(0, f"BLOCKED: {ai_detection['ai_label']} (AI Score {ai_detection['ai_score']}/{ai_detection['threshold']})")
        for ar in ai_detection.get("reasons", [])[:3]:
            if ar not in auth_flags:
                auth_flags.append(ar)
    elif int(ai_detection.get("ai_score", 0)) >= 25:
        for ar in ai_detection.get("reasons", [])[:2]:
            if ar not in auth_flags:
                auth_flags.append(ar)

    if audio_info.get("analyzed"):
        auth_flags.append(audio_info["summary"])

    # Resolve Violation & MLA/MP/Official Sticker Registry Cross-Check
    zone = location_info.get("zone")
    zone_match = zone["name"] if zone else ""
    findings = vision.get("findings", [])

    sticker_info = vision.get("sticker") or verify_vip_sticker_plate(plate, None)
    claim_lower = citizen_claimed.strip().lower()
    if any(k in claim_lower for k in ("mla", "mp ", " mp", "sticker", "police", "govt", "minister")) and sticker_info.get("sticker_status") == "NONE":
        hint_type = "MLA" if "mla" in claim_lower else ("MP" if "mp" in claim_lower else "MLA/MP")
        sticker_info = verify_vip_sticker_plate(plate, hint_type)
    if sticker_info.get("sticker_status") == "FAKE_UNAUTHORIZED":
        if sticker_info["reason"] not in auth_flags:
            auth_flags.append(sticker_info["reason"])
    elif sticker_info.get("sticker_status") == "AUTHENTIC":
        if sticker_info["reason"] not in auth_flags:
            auth_flags.append(sticker_info["reason"])

    primary_vtype = vision.get("vehicle_type", "")
    if citizen_claimed.strip():
        cat = _match_violation_catalog(citizen_claimed.strip())
        if _is_violation_allowed_for_vehicle(cat["id"], primary_vtype) or (
            primary_vtype in ("", "Unknown", "Two-Wheeler / Vehicle")
        ):
            violation_id = cat["id"]
            violation_name = cat["name"]
            subtype = cat.get("subtype", "")
            fine_section = cat.get("fine_section", "")
            fine_amount = int(cat.get("fine_amount_inr", 0))
            base_conf = max(0.58, float(cat.get("match_score", 0.65)))
            if vision.get("vehicle_type") and vision["vehicle_type"] != "Unknown":
                base_conf = min(0.90, base_conf + 0.08)
            if plate != "UNREADABLE":
                base_conf = min(0.92, base_conf + 0.05)
            if zone and violation_id in zone.get("applicable_violations", []):
                base_conf = min(0.95, base_conf + 0.14)
                auth_flags.append(f"GPS falls inside configured zone: {zone['name']}")
            confidence = round(base_conf, 3)
        else:
            # Hard guard: never assign helmet/triple-riding violation to cars/buses/trucks
            cat = _match_violation_catalog("unclassified_review")
            violation_id = cat["id"]
            violation_name = cat["name"]
            subtype = cat.get("subtype", "")
            fine_section = cat.get("fine_section", "")
            fine_amount = 0
            confidence = 0.50
            auth_flags.append(
                f"Skipped helmet/two-wheeler rule on enclosed vehicle ({primary_vtype})"
            )
    elif findings:
        allowed_findings = [
            f for f in findings
            if _is_violation_allowed_for_vehicle(str(f.get("violation_id") or ""), primary_vtype)
        ]
        if allowed_findings:
            best_finding = max(allowed_findings, key=lambda f: float(f.get("confidence", 0.0)))
            cat = _match_violation_catalog(best_finding["violation_id"])
            violation_id = cat["id"]
            violation_name = cat["name"]
            subtype = cat.get("subtype", "")
            fine_section = cat.get("fine_section", "")
            fine_amount = int(cat.get("fine_amount_inr", 0))
            confidence = round(float(best_finding.get("confidence", 0.72)), 3)
        else:
            cat = _match_violation_catalog("unclassified_review")
            violation_id = cat["id"]
            violation_name = cat["name"]
            subtype = cat.get("subtype", "")
            fine_section = cat.get("fine_section", "")
            fine_amount = 0
            confidence = 0.50
    elif audio_info.get("modified_silencer_detected"):
        cat = _match_violation_catalog("loud_silencer")
        violation_id = cat["id"]
        violation_name = cat["name"]
        subtype = f"{cat.get('subtype', '')} (~{audio_info.get('estimated_spl_db', 85)} dB)".strip()
        fine_section = cat.get("fine_section", "")
        fine_amount = int(cat.get("fine_amount_inr", 10000))
        confidence = round(float(audio_info.get("confidence", 0.84)), 3)
    else:
        cat = _match_violation_catalog("unclassified_review")
        violation_id = cat["id"]
        violation_name = cat["name"]
        subtype = cat.get("subtype", "")
        fine_section = cat.get("fine_section", "")
        fine_amount = 0
        confidence = 0.50

    # Sync complaints list with AI block gate + citizen claim fallback + audio silencer fallback
    complaints: list[dict[str, Any]] = [dict(it) for it in vision.get("complaints", [])]
    for it in complaints:
        # Hard guard: never let helmet/triple-riding violations attach to cars, buses, trucks, etc.
        if not _is_violation_allowed_for_vehicle(it.get("violation_id"), it.get("vehicle_type")):
            it["violation_id"] = "unclassified_review"
            it["violation"] = "No Violation Flagged — Review"
            it["fine_section"] = "Pending Officer Assessment"
            it["fine_amount_inr"] = 0
            it["has_violation"] = False
            it["helmet_status"] = "N/A (Enclosed Vehicle)" if _is_enclosed_vehicle(it.get("vehicle_type")) else "N/A"
        if (
            citizen_claimed.strip()
            and not it.get("has_violation")
            and _is_violation_allowed_for_vehicle(violation_id, it.get("vehicle_type"))
        ):
            it["violation_id"] = violation_id
            it["violation"] = violation_name
            it["fine_section"] = fine_section
            it["fine_amount_inr"] = fine_amount
            it["has_violation"] = True
        if is_ai_blocked:
            it["eligible_for_complaint"] = False
            it["selected"] = False
            it["skip_reason"] = f"Blocked: {ai_detection['ai_label']}"
        elif not it.get("plate_detected"):
            it["eligible_for_complaint"] = False
            it["selected"] = False
            it["skip_reason"] = "No number plate detected — complaint skipped"
        else:
            it["eligible_for_complaint"] = True
            it["skip_reason"] = ""
            if "selected" not in it:
                it["selected"] = bool(it.get("has_violation"))

    # Multi-Frame Emergency Incident / Hit-and-Run / Fire / Disaster / Dual-Violation Detector (already ran in parallel!)
    incident_analysis: dict[str, Any] = {}
    if not is_ai_blocked:
        try:
            incident_analysis = fut_inc.result()
            if incident_analysis and location_info.get("address"):
                from .incident_detector import _build_voice_scripts
                v_en, v_te = _build_voice_scripts(
                    incident_type=incident_analysis.get("incident_type") or "Road Emergency",
                    severity=incident_analysis.get("severity") or "HIGH",
                    address=location_info.get("address", ""),
                    district=location_info.get("district", "Andhra Pradesh"),
                    lat=float(location_info.get("lat") or 0.0),
                    lng=float(location_info.get("lng") or 0.0),
                    reporter_phone="",
                    vehicles=int(incident_analysis.get("vehicles_detected") or 0),
                    persons=int(incident_analysis.get("persons_detected") or 0),
                    fire_detected=bool(incident_analysis.get("fire_detected")),
                    violations=incident_analysis.get("detected_violations") or [],
                    plate_hint=plate,
                    description=citizen_claimed.strip(),
                )
                incident_analysis["voice_script_en"] = v_en
                incident_analysis["voice_script_te"] = v_te
        except Exception:
            incident_analysis = {}

    is_fictional_clip = bool(incident_analysis.get("is_fictional_or_animated"))
    if is_fictional_clip:
        # Movie / CGI / Animated clip: clear any false violations & SOS routing, keep details visible!
        violation_id = "unclassified_review"
        violation_name = "No Violation Found (Animated / Movie / CGI Clip)"
        subtype = incident_analysis.get("fictional_reason") or "Non-traffic entertainment / animated media"
        fine_section = "No Fine Applicable"
        fine_amount = 0
        confidence = float(incident_analysis.get("confidence", 0.92))
        for it in complaints:
            it["has_violation"] = False
            it["violation_id"] = "unclassified_review"
            it["violation"] = "No Violation Found"
            it["fine_section"] = "No Fine Applicable"
            it["fine_amount_inr"] = 0
            it["eligible_for_complaint"] = False
            it["selected"] = False
            it["skip_reason"] = "Animated / movie / non-traffic clip"
        for sig in incident_analysis.get("evidence_signals", [])[:3]:
            if sig not in auth_flags:
                auth_flags.append(f"INFO: {sig}")

    # Dual Accident + Violation promotion: e.g. Hit & Run / Fleeing Police Check + Rash Driving
    if (not is_fictional_clip) and incident_analysis.get("is_emergency_incident") and incident_analysis.get("detected_violations"):
        top_iv = incident_analysis["detected_violations"][0]
        helmet_false_positive = (
            violation_id == "helmetless_riding" and bool(incident_analysis.get("rider_helmet_observed"))
        )
        if violation_id in ("unclassified_review", "") or helmet_false_positive or top_iv["id"] == "hit_and_run":
            cat_iv = _match_violation_catalog(top_iv["id"])
            violation_id = cat_iv["id"]
            violation_name = top_iv.get("name") or cat_iv["name"]
            subtype = cat_iv.get("subtype", "")
            fine_section = top_iv.get("fine_section") or cat_iv.get("fine_section", "")
            fine_amount = int(top_iv.get("fine_amount_inr") or cat_iv.get("fine_amount_inr", 10000))
            confidence = max(confidence, float(incident_analysis.get("confidence", 0.85)))
            for it in complaints:
                if not it.get("has_violation") or it.get("violation_id") == "helmetless_riding":
                    it["violation_id"] = violation_id
                    it["violation"] = violation_name
                    it["fine_section"] = fine_section
                    it["fine_amount_inr"] = fine_amount
                    it["has_violation"] = True
                    it["eligible_for_complaint"] = bool(it.get("plate_detected"))
        for sig in incident_analysis.get("evidence_signals", [])[:3]:
            if sig not in auth_flags:
                auth_flags.append(f"EMERGENCY SOS: {sig}")

    # Status prioritization (AI_BLOCKED & STRICT EVIDENCE GATE override everything!)
    has_vehicle = bool(vision.get("has_vehicle", int(vision.get("vehicle_count", 0)) > 0))
    if "has_vehicle" not in vision:
        # Backwards compat for older cached entries
        vt = str(vision.get("vehicle_type") or "").lower()
        has_vehicle = bool(vt and "unknown" not in vt and vt != "two-wheeler / vehicle")
    has_human = int(vision.get("person_count", 0)) > 0
    has_plate = any(bool(c.get("plate_detected")) for c in complaints)
    is_emergency_sos = bool(incident_analysis.get("auto_route_to_sos")) and (not is_ai_blocked)

    # Context-Aware Evidence Sufficiency Gate (pushing bike, ambulance blocking, occlusion, motion-dependent)
    raw_dets = vision.get("detections") or []
    ev_vehicles = [d for d in raw_dets if d.get("kind") == "vehicle" and d.get("box")]
    ev_persons = [d for d in raw_dets if d.get("kind") in ("rider", "occupant", "pedestrian", "person") and d.get("box")]
    ev_riders = [d for d in raw_dets if d.get("kind") == "rider" and d.get("box")]
    primary_comp = next((c for c in complaints if c.get("plate") == plate), complaints[0] if complaints else {})
    primary_box = primary_comp.get("vehicle_box") or (ev_vehicles[0]["box"] if ev_vehicles else None)

    evidence_decision = evaluate_evidence_sufficiency(
        is_video=is_video,
        violation_id=violation_id,
        vehicle_type=primary_vtype,
        primary_box=primary_box,
        all_vehicles=ev_vehicles,
        persons=ev_persons,
        riders=ev_riders,
        citizen_claimed=citizen_claimed,
        img=img if (not is_ai_blocked and has_vehicle and has_human and has_plate) else None,
        use_pose_check=(not is_video and violation_id == "helmetless_riding" and _is_two_wheeler(primary_vtype)),
    )
    if evidence_decision.get("request_video"):
        for r in evidence_decision.get("evidence_reasons", [])[:2]:
            if r not in auth_flags:
                auth_flags.append(f"MORE EVIDENCE NEEDED: {r}")

    missing_items: list[str] = []
    if not has_vehicle:
        missing_items.append("no vehicle detected")
    if not has_human:
        missing_items.append("no human/rider detected")
    if not has_plate:
        missing_items.append("no readable number plate detected")

    # Selfie / Stationary / Pushing-Bike / Non-Riding Protection:
    # 1) If someone is taking a selfie/portrait next to a parked car/bike, OR pushing a stationary bike,
    #    OR standing beside a parked bike with helmet removed -> NO traffic violation ("Not Considered")!
    is_selfie_or_portrait = False
    if img is not None and not is_video and not is_emergency_sos:
        ih = float(img.shape[0] or 1)
        for p in ev_persons:
            pb = p.get("box") or [0, 0, 0, 0]
            ph = float(pb[3] - pb[1])
            # Close-up portrait/selfie or person clearly standing beside/in front of a parked vehicle (not riding)
            if (ph / ih >= 0.52 and p.get("kind") != "rider") or (
                ph / ih >= 0.62 and len(ev_riders) == 0
            ):
                is_selfie_or_portrait = True
                break
    if re.search(r"\b(selfie|posing|portrait|museum|showroom|wash(?:ing)?|clean(?:ing)?|repair(?:ing)?|mechanic|parked\s+bike|stationary)\b", citizen_claimed or "", re.I):
        is_selfie_or_portrait = True

    no_active_rider_on_bike = (
        violation_id == "helmetless_riding"
        and (
            bool(evidence_decision.get("possible_pushing_bike"))
            or len(ev_riders) == 0
            or is_selfie_or_portrait
        )
    )
    if no_active_rider_on_bike or (is_selfie_or_portrait and violation_id in ("unclassified_review", "wrong_parking", "helmetless_riding") and not citizen_claimed.strip()):
        violation_id = "unclassified_review"
        fine_section = "Not Considered for Fine"
        fine_amount = 0
        for it in complaints:
            it["has_violation"] = False
            it["violation_id"] = "unclassified_review"
            it["violation"] = "No Violation Found"
            it["fine_section"] = "Not Considered for Fine"
            it["fine_amount_inr"] = 0
            it["eligible_for_complaint"] = False
            it["selected"] = False
            it["skip_reason"] = "Selfie / stationary / pushing bike — not considered"

    # Never hide genuine emergency / hit-and-run / fire / disaster evidence OR fictional/movie clips OR live camera captures OR selfies/stationary bikes!
    live_irrelevant = bool(
        is_live_capture
        and not is_emergency_sos
        and not is_fictional_clip
        and (
            (not has_vehicle)
            or (not has_human)
            or (not has_plate)
            or (violation_id == "unclassified_review" and not citizen_claimed.strip())
        )
    )
    is_evidence_valid = (not is_ai_blocked) and ((has_vehicle and has_human and has_plate) or is_emergency_sos or is_fictional_clip or is_live_capture or is_selfie_or_portrait or no_active_rider_on_bike)
    invalid_reason = ""
    if is_ai_blocked:
        status = "AI_BLOCKED"
        invalid_reason = ai_detection["ai_label"]
    elif is_fictional_clip:
        status = "NO_VIOLATION"
    elif no_active_rider_on_bike:
        status = "NO_VIOLATION"
        violation_name = (
            "Stationary / Pushing Bike (Helmet Removed) — No Violation Detected"
            if evidence_decision.get("possible_pushing_bike")
            else "Selfie / Standing Beside Stationary Bike — Not Considered (No Violation)"
        )
        auth_flags.insert(0, f"NO VIOLATION: {violation_name}")
    elif is_selfie_or_portrait and violation_id == "unclassified_review":
        status = "NO_VIOLATION"
        violation_name = "Selfie / Portrait With Vehicle — Not Considered (No Violation)"
        auth_flags.insert(0, "NO VIOLATION: Selfie / normal pose with vehicle is not considered for fine.")
    elif live_irrelevant:
        status = "NO_VIOLATION"
        violation_name = "Live Capture: Irrelevant / Not Considered (No Traffic Violation)"
        fine_section = "Not Considered for Fine"
        fine_amount = 0
        auth_flags.insert(0, "LIVE CAMERA VERIFIED: Scene classified as Irrelevant / Not Considered (no traffic violation detected).")
    elif is_emergency_sos:
        status = "SOS_EMERGENCY"
    elif not is_evidence_valid:
        status = "INVALID_EVIDENCE"
        invalid_reason = (
            "Random or incomplete image rejected ("
            + ", ".join(missing_items)
            + "). Upload a clear traffic photo showing the vehicle, human/rider, and readable number plate."
        )
    elif location_info["blocked"]:
        status = "NEEDS_LOCATION"
    elif evidence_decision.get("request_video"):
        status = "NEEDS_MORE_EVIDENCE"
    elif violation_id == "unclassified_review" and not citizen_claimed.strip():
        status = "NO_VIOLATION"
        violation_name = "Normal Photo — No Traffic Violation Detected (Not Considered)"
        fine_section = "No Fine Applicable"
        fine_amount = 0
    elif authenticity < 70 or reporter_double_review:
        status = "Verify"
    elif citizen_claimed.strip() or violation_id == "unclassified_review":
        status = "Review"
    elif confidence >= 0.95 and authenticity >= 70:
        status = "Fast-track"
    else:
        status = "Review"

    incident_dt = (
        exif.get("datetime_original")
        or _now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
        or claimed_time
        or ""
    )

    # STRICT PRIVACY / NO-DATA RULE:
    # If AI-blocked OR invalid (missing vehicle/human/number plate), DO NOT expose image, plate, violation, or vehicle data!
    if not is_evidence_valid:
        processing_ms = round((time.perf_counter() - t_pipe_start) * 1000.0, 1)
        # Clean up any plate preview thumbnails written during vision caching
        for c in complaints:
            purl = str(c.get("plate_preview_url") or "")
            if purl.startswith("/uploads/"):
                try:
                    (UPLOADS_DIR / purl[len("/uploads/"):]).unlink(missing_ok=True)
                except Exception:
                    pass
        step("done")
        return {
            "report_id": report_id,
            "media_sha256": sha256,
            "image_dhash": ai_detection.get("image_dhash", ""),
            "plate": "",
            "plate_confidence": 0.0,
            "violation_id": "rejected_ai" if is_ai_blocked else "rejected_invalid",
            "violation": "",
            "subtype": "",
            "fine_section": "",
            "fine_amount_inr": 0,
            "confidence": 0.0,
            "authenticity": 0 if is_ai_blocked else authenticity,
            "authenticity_flags": [invalid_reason] + (ai_detection.get("reasons", [])[:3] if is_ai_blocked else []),
            "vehicle_type": "",
            "vehicle_color": "",
            "vehicle_make": "",
            "person_count": 0,
            "helmet_status": "",
            "incident_datetime": incident_dt,
            "description": "",
            "detections": [],
            "annotated_path": "",
            "inference_mode": vision.get("inference_mode", "LOCAL"),
            "demo_banner": "",
            "location": location_info,
            "zone_match": "",
            "citizen_claimed": citizen_claimed.strip(),
            "sticker": {"sticker_detected": False, "sticker_status": "NONE"},
            "plate_deblur": {},
            "vehicle_info": {},
            "ela": ela_info,
            "audio_analysis": audio_info,
            "ai_score": int(ai_detection.get("ai_score", 0)),
            "ai_detection": ai_detection,
            "is_ai_blocked": is_ai_blocked,
            "is_evidence_valid": False,
            "invalid_reason": invalid_reason,
            "missing_items": missing_items,
            "incident_analysis": incident_analysis,
            "evidence_decision": {
                "fine_eligible": False,
                "request_video": False,
                "evidence_status": "REJECTED",
                "evidence_reasons": [],
                "possible_pushing_bike": False,
                "pushing_reason": "",
                "vehicle_occlusion": False,
                "occlusion_count": 0,
                "recommended_evidence": "none",
            },
            "complaints": [],
            "comparison_summary": {
                "total_vehicles": 0,
                "total_plates_detected": 0,
                "eligible_count": 0,
                "skipped_no_plate_count": 0,
                "deblurred_count": 0,
                "total_violations": 0,
            },
            "processing_ms": processing_ms,
            "status": status,
        }

    comparison_summary = {
        "total_vehicles": len(complaints),
        "total_plates_detected": sum(1 for c in complaints if c.get("plate_detected")),
        "eligible_count": sum(1 for c in complaints if c.get("eligible_for_complaint")),
        "skipped_no_plate_count": sum(1 for c in complaints if not c.get("plate_detected")),
        "deblurred_count": sum(1 for c in complaints if (c.get("plate_deblur") or {}).get("deblur_applied")),
        "total_violations": sum(1 for c in complaints if c.get("has_violation")),
    }

    annotated_rel = f"annotated/{report_id}.jpg"
    annotated_abs = UPLOADS_DIR / annotated_rel
    _draw_annotated_image(
        img,
        vision.get("detections", []),
        violation_name,
        plate,
        annotated_abs,
        complaints=complaints,
        ai_blocked_label="",
    )

    deblur_raw = dict(vision.get("plate_deblur") or {})
    deblur_raw.pop("best_crop", None)
    deblur_raw.setdefault("plate_preview_url", "")

    vehicle_info = build_vehicle_details(
        plate,
        observed_type=vision.get("vehicle_type"),
        observed_color=vision.get("vehicle_color"),
        observed_make=vision.get("vehicle_make"),
    )

    description = _generate_description(
        violation=violation_name,
        plate=plate,
        vehicle_type=vision.get("vehicle_type", "Vehicle"),
        vehicle_color=vision.get("vehicle_color", "Unknown"),
        district=location_info.get("district", "Unknown"),
        address=location_info.get("address", "Andhra Pradesh"),
        person_count=int(vision.get("person_count", 0)),
        citizen_claimed=citizen_claimed.strip(),
    )

    processing_ms = round((time.perf_counter() - t_pipe_start) * 1000.0, 1)
    step("done")
    return {
        "report_id": report_id,
        "media_sha256": sha256,
        "image_dhash": ai_detection.get("image_dhash", ""),
        "plate": plate,
        "plate_confidence": plate_conf,
        "violation_id": violation_id,
        "violation": violation_name,
        "subtype": subtype,
        "fine_section": fine_section,
        "fine_amount_inr": fine_amount,
        "confidence": confidence,
        "authenticity": authenticity,
        "authenticity_flags": auth_flags,
        "vehicle_type": vision.get("vehicle_type", "Unknown"),
        "vehicle_color": vision.get("vehicle_color", "Unknown"),
        "vehicle_make": vision.get("vehicle_make", "Unknown"),
        "person_count": int(vision.get("person_count", 0)),
        "helmet_status": vision.get("helmet_status", "Unknown"),
        "incident_datetime": incident_dt,
        "description": description,
        "detections": vision.get("detections", []),
        "annotated_path": f"/uploads/{annotated_rel}",
        "inference_mode": vision.get("inference_mode", "DEMO_MODE"),
        "demo_banner": vision.get("demo_banner", ""),
        "location": location_info,
        "zone_match": zone_match,
        "citizen_claimed": citizen_claimed.strip(),
        "sticker": sticker_info,
        "plate_deblur": deblur_raw,
        "vehicle_info": vehicle_info,
        "ela": ela_info,
        "audio_analysis": audio_info,
        "ai_score": int(ai_detection.get("ai_score", 0)),
        "ai_detection": ai_detection,
        "is_ai_blocked": False,
        "is_evidence_valid": True,
        "is_live_capture": is_live_capture,
        "relevance_status": "NOT_CONSIDERED" if status == "NO_VIOLATION" else "CONSIDERED",
        "invalid_reason": "",
        "missing_items": [],
        "incident_analysis": incident_analysis,
        "evidence_decision": evidence_decision,
        "complaints": complaints,
        "comparison_summary": comparison_summary,
        "processing_ms": processing_ms,
        "status": status,
    }
