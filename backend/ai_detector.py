"""Fast multi-layer AI-generated & AI-edited image detector for ChallanKarta.

Detects:
  1. Explicit container metadata / C2PA / JUMBF / XMP / IPTC / EXIF / PNG chunks
     from ChatGPT, OpenAI, DALL-E, Sora, Google Gemini, Imagen, SynthID,
     Adobe Firefly / Generative Fill, Midjourney, Stable Diffusion, Flux,
     Grok, Meta AI, Canva Magic, ComfyUI, Automatic1111, etc.
  2. Client-side pre-compression raw metadata hints (so EXIF/XMP/C2PA is never
     lost if the browser resizes a large camera photo).
  3. Digital graphic overlay / annotation edits (e.g., red callout boxes, arrows,
     text labels added in editors / GPT tools).
  4. Multi-scale ELA splicing + high-frequency noise residual inconsistency +
     FFT periodic upsampling + YCrCb chroma/luma HF forensics.
  5. Perceptual dHash comparison against previously submitted reports to flag
     tampered / AI-edited duplicates of an existing photo.
"""

from __future__ import annotations

import os
import re
import struct
import threading
import time
import zlib
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image

from .database import APP_DIR, WEIGHTS_DIR, db_session

AI_SCORE_BLOCK_THRESHOLD = int(os.getenv("AI_SCORE_BLOCK_THRESHOLD", "55"))
# Optional local pure-PyTorch ViT-B/16 weights (dima806/ai_vs_real_image_detection model.safetensors)
# Zero `transformers` / `kernels._rust` dependency — safe under strict Windows Application Control policies.
NEURAL_AI_WEIGHTS_PATH = Path(os.getenv("AI_DETECTOR_WEIGHTS_PATH", str(WEIGHTS_DIR / "ai_detector.safetensors")))
NEURAL_AI_MODEL_ID = os.getenv("AI_DETECTOR_MODEL_ID", "dima806/ai_vs_real_image_detection")
_NEURAL_MODEL: Any = None
_NEURAL_TRANSFORM: Any = None
_NEURAL_LOAD_FAILED = False
_NEURAL_LOCK = threading.Lock()
_BACKFILL_DONE = False

# Strong AI generator / editor signatures matched against metadata, C2PA, XMP, PNG chunks, and filenames.
# Each entry: (provider_label, category, regex_pattern)
# category: "AI_GENERATOR" | "AI_EDITOR" | "C2PA_AI" | "PHOTO_EDITOR"
_METADATA_SIGNATURES: list[tuple[str, str, re.Pattern[str]]] = [
    ("OpenAI / ChatGPT", "AI_GENERATOR", re.compile(r"\b(chatgpt|openai|gpt-?4o|gpt-?image|dall[·\- ]?e|sora)\b", re.I)),
    ("Google Gemini / Imagen", "AI_GENERATOR", re.compile(r"\b(gemini|imagen|synthid|google\s+ai|made\s+with\s+google\s+ai|nano\s*banana)\b", re.I)),
    ("Google Generative Media", "AI_GENERATOR", re.compile(r"(google\s+generative|ai\s+generated\s+by\s+google|com\.google\.ai)", re.I)),
    ("C2PA AI Content Credentials", "C2PA_AI", re.compile(r"(trainedalgorithmicmedia|compositewithtrainedalgorithmicmedia|algorithmicmedia|digital_source_type|c2pa\.ai_generative)", re.I)),
    ("C2PA Manifest", "C2PA_INFO", re.compile(r"(c2pa\.claim|c2pa\.assertions|urn:c2pa|content\s*credentials|jumbf.*c2pa)", re.I)),
    ("Midjourney", "AI_GENERATOR", re.compile(r"\bmidjourney\b", re.I)),
    ("Stable Diffusion / Flux", "AI_GENERATOR", re.compile(r"\b(stable[\s_-]?diffusion|stability[\s_-]?ai|sdxl|comfyui|automatic1111|invokeai|novelai|black\s*forest\s*labs|flux\.?1|flux[\s_-]?dev|flux[\s_-]?pro)\b", re.I)),
    ("Adobe Firefly / Generative Fill", "AI_EDITOR", re.compile(r"\b(adobe\s*firefly|firefly|generative\s*fill|generative\s*expand|generative\s*remove|genfill)\b", re.I)),
    ("xAI Grok / Aurora", "AI_GENERATOR", re.compile(r"\b(grok|xai\s*aurora)\b", re.I)),
    ("Microsoft Copilot / Bing Creator", "AI_GENERATOR", re.compile(r"\b(bing\s*image\s*creator|copilot\s*designer|microsoft\s*designer)\b", re.I)),
    ("Meta AI", "AI_GENERATOR", re.compile(r"\b(meta\s*ai|imagine\s*with\s*meta)\b", re.I)),
    ("AI Art / Editor Tool", "AI_GENERATOR", re.compile(r"\b(ideogram|leonardo\.?ai|recraft|krea\.?ai|runwayml|dreamina|playground\s*ai|nightcafe|craiyon|lexica|tensor\.?art|civitai|fooocus|remaker|photoroom\s*ai|remini|cleanup\.?pictures|magic\s*eraser|magic\s*studio|canva\s*magic)\b", re.I)),
    ("Explicit AI-Generated Tag", "AI_GENERATOR", re.compile(r"(ai[\s_-]?generated|generated[\s_-]?by[\s_-]?ai|ai[\s_-]?edited|edited[\s_-]?with[\s_-]?ai|synthetic[\s_-]?media|created\s+with\s+ai|made\s+with\s+ai)", re.I)),
    ("Image Editing Software", "PHOTO_EDITOR", re.compile(r"\b(adobe\s*photoshop|lightroom|gimp|snapseed|picsart|facetune|inshot|pixlr|photopea|affinity\s*photo|coreldraw|illustrator|canva|paint\.net|meitu|youcam|remini|peachy)\b", re.I)),
]

# Suspicious OCR watermark / annotation phrases inside the image itself
_OCR_WATERMARK_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AI watermark / label in image", re.compile(r"\b(chatgpt|openai|gemini|dall[- ]?e|midjourney|synthid|ai[\s-]?generated|made\s+with\s+ai|created\s+by\s+ai|firefly|imagen)\b", re.I)),
    ("Edited / callout annotation text", re.compile(r"\b(fake\s*(number\s*)?plate|edited\s*(image|photo)|sample\s*only|mockup|demo\s*image|photoshopped|doctored)\b", re.I)),
]


def compute_dhash(img_bgr: np.ndarray) -> str:
    """Compute a fast 64-bit perceptual difference hash (16 hex chars)."""
    try:
        small = cv2.resize(img_bgr, (9, 8), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        bits = (gray[:, 1:] > gray[:, :-1]).flatten()
        val = 0
        for b in bits:
            val = (val << 1) | (1 if b else 0)
        return f"{val:016x}"
    except Exception:
        return ""


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Bitwise Hamming distance between two 64-bit hex dHashes."""
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except Exception:
        return 64


def _extract_png_text_chunks(raw: bytes) -> list[str]:
    """Parse PNG tEXt / zTXt / iTXt / eXIf metadata chunks."""
    texts: list[str] = []
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return texts
    pos = 8
    total = len(raw)
    while pos + 8 <= total:
        try:
            length = struct.unpack(">I", raw[pos : pos + 4])[0]
            ctype = raw[pos + 4 : pos + 8]
            data = raw[pos + 8 : pos + 8 + length]
            pos += 12 + length
            if ctype == b"IEND" or length > 2_000_000:
                break
            if ctype == b"tEXt":
                texts.append(data.decode("latin-1", errors="ignore"))
            elif ctype == b"iTXt":
                parts = data.split(b"\x00", 5)
                if len(parts) >= 6:
                    comp_flag = parts[1][:1] == b"\x01"
                    body = parts[5]
                    if comp_flag:
                        try:
                            body = zlib.decompress(body)
                        except Exception:
                            pass
                    texts.append(parts[0].decode("latin-1", errors="ignore") + "=" + body.decode("utf-8", errors="ignore"))
                else:
                    texts.append(data.decode("utf-8", errors="ignore"))
            elif ctype == b"zTXt":
                parts = data.split(b"\x00", 1)
                if len(parts) == 2 and len(parts[1]) >= 2:
                    try:
                        body = zlib.decompress(parts[1][1:])
                        texts.append(parts[0].decode("latin-1", errors="ignore") + "=" + body.decode("utf-8", errors="ignore"))
                    except Exception:
                        pass
            elif ctype == b"eXIf":
                texts.append(data.decode("latin-1", errors="ignore"))
        except Exception:
            break
    return texts


def _extract_jpeg_app_segments(raw: bytes) -> list[str]:
    """Extract readable ASCII/UTF-8 strings from JPEG APP0-APP15 & COM metadata markers."""
    segments: list[str] = []
    if not raw.startswith(b"\xff\xd8"):
        return segments
    pos = 2
    total = len(raw)
    while pos + 4 <= total:
        if raw[pos] != 0xFF:
            break
        marker = raw[pos + 1]
        if marker in (0xDA, 0xD9):  # Start of scan / end of image
            break
        if marker in (0x01,) or (0xD0 <= marker <= 0xD7):
            pos += 2
            continue
        length = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
        if length < 2 or pos + 2 + length > total:
            break
        # APP1 (EXIF/XMP), APP11 (JUMBF/C2PA), APP13 (IPTC/Photoshop), COM
        if marker in (0xE1, 0xE2, 0xEB, 0xEC, 0xED, 0xFE):
            chunk = raw[pos + 4 : pos + 2 + length]
            segments.append(chunk.decode("latin-1", errors="ignore"))
        pos += 2 + length
    return segments


def _extract_text_blob_for_scan(media_path: Path | None, raw_bytes: bytes | None = None, client_metadata_hint: str = "") -> tuple[str, dict[str, str]]:
    """Build combined searchable text from EXIF, XMP, JUMBF/C2PA, PNG chunks, and client metadata hints."""
    parts: list[str] = []
    tag_summary: dict[str, str] = {}

    if client_metadata_hint:
        parts.append(client_metadata_hint[:16000])

    raw = raw_bytes
    if raw is None and media_path is not None and media_path.exists():
        try:
            # Read up to 2 MB (covers headers, APP11 C2PA/JUMBF, XMP, PNG text chunks)
            size = media_path.stat().st_size
            with media_path.open("rb") as f:
                head = f.read(min(size, 1_500_000))
                tail = b""
                if size > 1_500_000:
                    f.seek(max(0, size - 256_000))
                    tail = f.read(256_000)
                raw = head + tail
        except Exception:
            raw = None

    if raw:
        parts.extend(_extract_png_text_chunks(raw))
        parts.extend(_extract_jpeg_app_segments(raw))
        # WebP XMP/EXIF/C2PA fallback: also extract printable ASCII runs from first 256 KB
        if raw[:4] == b"RIFF" or b"c2pa" in raw[:300_000].lower() or b"chatgpt" in raw[:300_000].lower() or b"gemini" in raw[:300_000].lower() or b"openai" in raw[:300_000].lower():
            sample = raw[:300_000]
            ascii_runs = re.findall(rb"[ -~]{4,}", sample)
            parts.append(" ".join(r.decode("ascii", errors="ignore") for r in ascii_runs[:1200]))

    if media_path is not None and media_path.exists():
        try:
            with Image.open(media_path) as img:
                exif = img.getexif()
                if exif:
                    for k, v in exif.items():
                        name = str(ExifTags.TAGS.get(k, k))
                        if name in ("Make", "Model", "Software", "Artist", "ImageDescription", "Copyright", "ProcessingSoftware", "HostComputer"):
                            s = str(v).strip()
                            if s:
                                tag_summary[name] = s[:200]
                                parts.append(f"{name}={s}")
                    try:
                        exif_ifd = exif.get_ifd(0x8769)
                        for tid, label in ((37510, "UserComment"), (42036, "LensModel")):
                            if tid in exif_ifd:
                                s = str(exif_ifd[tid]).strip()
                                if s:
                                    tag_summary[label] = s[:200]
                                    parts.append(f"{label}={s}")
                    except Exception:
                        pass
                info = getattr(img, "info", {}) or {}
                for k in ("parameters", "prompt", "workflow", "Software", "Description", "Comment", "Author", "xmp", "XML:com.adobe.xmp"):
                    val = info.get(k)
                    if val:
                        s = val.decode("utf-8", errors="ignore") if isinstance(val, (bytes, bytearray)) else str(val)
                        tag_summary[str(k)] = s[:200]
                        parts.append(f"{k}={s[:4000]}")
        except Exception:
            pass

    return "\n".join(parts), tag_summary


def inspect_metadata_for_ai(
    media_path: Path | None = None,
    raw_bytes: bytes | None = None,
    client_metadata_hint: str = "",
    filename: str = "",
) -> dict[str, Any]:
    """Inspect image bytes, EXIF, XMP, C2PA, and PNG chunks for AI-generator / AI-editor signatures."""
    blob, tags = _extract_text_blob_for_scan(media_path, raw_bytes, client_metadata_hint)
    fn_text = filename or (media_path.name if media_path else "")

    hits: list[dict[str, str]] = []
    seen_providers: set[str] = set()
    is_ai_gen = False
    is_ai_edit = False
    has_c2pa_manifest = False
    has_photo_editor = False
    primary_source = ""

    # Scan metadata blob
    for provider, cat, pat in _METADATA_SIGNATURES:
        m = pat.search(blob)
        if m:
            matched_token = m.group(0).strip()
            if cat == "C2PA_INFO":
                has_c2pa_manifest = True
                if provider not in seen_providers:
                    seen_providers.add(provider)
                    hits.append({"provider": provider, "category": cat, "token": matched_token})
                continue
            if provider not in seen_providers:
                seen_providers.add(provider)
                hits.append({"provider": provider, "category": cat, "token": matched_token})
            if cat in ("AI_GENERATOR", "C2PA_AI"):
                is_ai_gen = True
                if not primary_source:
                    primary_source = provider
            elif cat == "AI_EDITOR":
                is_ai_edit = True
                if not primary_source:
                    primary_source = provider
            elif cat == "PHOTO_EDITOR":
                has_photo_editor = True
                if not primary_source:
                    primary_source = provider

    # Check original filename hints (e.g. "ChatGPT Image Dec 21, 2026.png", "Gemini_Generated_Image_xxx.png")
    if fn_text:
        fn_pat = re.compile(
            r"(chatgpt|dall[-_ ]?e|gemini[-_ ]?generated|imagen|firefly|midjourney|stable[-_ ]?diffusion|comfyui|grok[-_ ]?image|ai[-_ ]?generated|copilot[-_ ]?designer)",
            re.I,
        )
        m_fn = fn_pat.search(fn_text)
        if m_fn:
            tok = m_fn.group(0)
            label = f"Filename AI signature ({tok})"
            if label not in seen_providers:
                seen_providers.add(label)
                hits.append({"provider": label, "category": "AI_GENERATOR", "token": tok})
            is_ai_gen = True
            if not primary_source:
                primary_source = tok

    # Stable Diffusion PNG parameters block check
    if "Negative prompt:" in blob and ("Steps:" in blob or "Sampler:" in blob or "CFG scale:" in blob):
        is_ai_gen = True
        if "Stable Diffusion parameters" not in seen_providers:
            seen_providers.add("Stable Diffusion parameters")
            hits.append({"provider": "Stable Diffusion / A1111", "category": "AI_GENERATOR", "token": "Negative prompt + Steps"})
        primary_source = primary_source or "Stable Diffusion / A1111"

    return {
        "is_ai_generated": is_ai_gen,
        "is_ai_edited": is_ai_edit,
        "has_c2pa_manifest": has_c2pa_manifest,
        "has_photo_editor": has_photo_editor,
        "primary_source": primary_source,
        "hits": hits,
        "tags": tags,
    }


def detect_digital_overlay(img_bgr: np.ndarray) -> dict[str, Any]:
    """Detect unnatural flat saturated graphic overlays (red boxes, arrows, callout badges, meme edits)."""
    try:
        h, w = img_bgr.shape[:2]
        if max(h, w) > 512:
            scale = 512.0 / max(h, w)
            work = cv2.resize(img_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            work = img_bgr
        wh, ww = work.shape[:2]
        area = float(max(1, wh * ww))

        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)

        # Flat, highly saturated digital RGB paint (almost never occurs naturally in road scenes)
        vivid = (hsv[:, :, 1] >= 185) & (hsv[:, :, 2] >= 175) & (grad < 10.0)
        vivid_pct = 100.0 * float(np.count_nonzero(vivid)) / area

        # Specifically check red graphic annotation regions (bounding box / arrow / banner)
        red_mask = (((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 172)) & (hsv[:, :, 1] >= 190) & (hsv[:, :, 2] >= 180) & (grad < 14.0)).astype(np.uint8)
        n_red, _, st_red, _ = cv2.connectedComponentsWithStats(red_mask)
        max_red_pct = 0.0
        if n_red > 1:
            max_red_pct = 100.0 * float(st_red[1:, cv2.CC_STAT_AREA].max()) / area

        n_viv, _, st_viv, _ = cv2.connectedComponentsWithStats(vivid.astype(np.uint8))
        max_vivid_cc_pct = 0.0
        if n_viv > 1:
            max_vivid_cc_pct = 100.0 * float(st_viv[1:, cv2.CC_STAT_AREA].max()) / area

        detected = bool((max_red_pct >= 0.25 and vivid_pct >= 0.28) or (max_vivid_cc_pct >= 0.40 and vivid_pct >= 0.50))
        return {
            "overlay_detected": detected,
            "vivid_pct": round(vivid_pct, 3),
            "max_vivid_cc_pct": round(max_vivid_cc_pct, 3),
            "max_red_pct": round(max_red_pct, 3),
        }
    except Exception:
        return {"overlay_detected": False, "vivid_pct": 0.0, "max_vivid_cc_pct": 0.0, "max_red_pct": 0.0}


def compute_noise_inconsistency(img_bgr: np.ndarray) -> dict[str, Any]:
    """Check block-level high-frequency noise residual variance to spot inpainting / splicing."""
    try:
        h, w = img_bgr.shape[:2]
        if max(h, w) > 512:
            scale = 512.0 / max(h, w)
            work = cv2.resize(img_bgr, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        else:
            work = img_bgr
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        wh, ww = gray.shape
        bh, bw = max(16, wh // 8), max(16, ww // 8)
        mads = []
        for y in range(0, wh - bh + 1, bh):
            for x in range(0, ww - bw + 1, bw):
                blk = lap[y : y + bh, x : x + bw]
                mads.append(float(np.median(np.abs(blk))) * 1.4826)
        arr = np.array(mads, dtype=np.float32)
        if len(arr) < 8:
            return {"noise_cv": 0.0, "p95_p25": 0.0, "flat_ratio": 0.0, "inconsistent": False}
        nz = arr[arr > 0.25]
        flat_ratio = float(np.mean(arr < 0.8))
        noise_cv = float(np.std(nz) / max(0.5, np.mean(nz))) if len(nz) >= 6 else 0.0
        p95_p25 = float(np.percentile(arr, 95) / max(0.3, np.percentile(arr, 25)))
        inconsistent = bool(noise_cv >= 0.72 and p95_p25 >= 4.2 and flat_ratio < 0.65)
        return {
            "noise_cv": round(noise_cv, 3),
            "p95_p25": round(p95_p25, 2),
            "flat_ratio": round(flat_ratio, 3),
            "inconsistent": inconsistent,
        }
    except Exception:
        return {"noise_cv": 0.0, "p95_p25": 0.0, "flat_ratio": 0.0, "inconsistent": False}


def compute_fft_and_chroma_forensics(img_bgr: np.ndarray) -> dict[str, Any]:
    """Measure diffusion/GAN latent chroma-to-luma HF ratio and FFT periodic upsampling spikes."""
    try:
        h, w = img_bgr.shape[:2]
        s = min(256, h, w)
        if s < 64:
            return {"chroma_luma_ratio": 0.0, "fft_spike_ratio": 0.0, "hf_mid_ratio": 0.0, "luma_hf": 0.0, "ai_spectrum_hint": False}

        crop = img_bgr[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # YCrCb chroma vs luma high-frequency energy: AI latents stay unusually high in Cb/Cr HF relative to Y
        ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y_hf = float(np.std(cv2.Laplacian(ycrcb[:, :, 0], cv2.CV_32F)))
        c_hf = float(
            0.5 * (np.std(cv2.Laplacian(ycrcb[:, :, 1], cv2.CV_32F)) + np.std(cv2.Laplacian(ycrcb[:, :, 2], cv2.CV_32F)))
        )
        c_y_ratio = c_hf / max(0.5, y_hf) if y_hf >= 2.0 else 0.0

        # 2D FFT radial spectrum & spike anomaly via cv2.dft (SIMD accelerated)
        win = np.outer(np.hanning(s), np.hanning(s)).astype(np.float32)
        dft = cv2.dft(gray * win, flags=cv2.DFT_COMPLEX_OUTPUT)
        mag_raw = cv2.magnitude(dft[:, :, 0], dft[:, :, 1])
        mag = np.log1p(np.fft.fftshift(mag_raw))
        yy, xx = np.ogrid[:s, :s]
        r = np.hypot(yy - s // 2, xx - s // 2)
        mid = float(mag[(r >= s * 0.12) & (r < s * 0.32)].mean())
        high = float(mag[(r >= s * 0.32) & (r < s * 0.48)].mean())
        high_ring = mag[(r >= s * 0.25) & (r < s * 0.49)]
        spike_ratio = float(np.percentile(high_ring, 99.9) / max(0.1, float(np.median(high_ring))))
        hf_mid = high / max(0.1, mid)

        # Natural photos typically have c_y_ratio < 0.085 on road scenes; avoid firing on flat synthetic test drawings
        ai_spectrum_hint = bool(y_hf >= 4.0 and c_y_ratio >= 0.115 and spike_ratio >= 1.33)
        return {
            "chroma_luma_ratio": round(c_y_ratio, 3),
            "fft_spike_ratio": round(spike_ratio, 3),
            "hf_mid_ratio": round(hf_mid, 3),
            "luma_hf": round(y_hf, 2),
            "ai_spectrum_hint": ai_spectrum_hint,
        }
    except Exception:
        return {"chroma_luma_ratio": 0.0, "fft_spike_ratio": 0.0, "hf_mid_ratio": 0.0, "luma_hf": 0.0, "ai_spectrum_hint": False}


def check_ocr_ai_watermarks(ocr_texts: list[str]) -> list[str]:
    """Check any OCR text read from the image for AI watermarks or fake/edited labels."""
    joined = " ".join(t for t in ocr_texts if t)
    if not joined.strip():
        return []
    found: list[str] = []
    for label, pat in _OCR_WATERMARK_PATTERNS:
        m = pat.search(joined)
        if m:
            found.append(f"{label}: '{m.group(0)}'")
    return found


def backfill_report_dhashes() -> None:
    """Compute and store perceptual dHash for older report rows that have an empty image_dhash."""
    global _BACKFILL_DONE
    if _BACKFILL_DONE:
        return
    _BACKFILL_DONE = True
    try:
        with db_session() as conn:
            rows = conn.execute(
                """
                SELECT id, media_path FROM reports
                WHERE (image_dhash IS NULL OR image_dhash = '')
                  AND media_type = 'image' AND media_path LIKE '/uploads/%'
                ORDER BY created_at DESC LIMIT 200
                """
            ).fetchall()
            updates: list[tuple[str, str]] = []
            for r in rows:
                rel = str(r["media_path"]).lstrip("/")
                abs_p = APP_DIR / rel
                if abs_p.exists():
                    im = cv2.imread(str(abs_p))
                    if im is not None:
                        dh = compute_dhash(im)
                        if dh:
                            updates.append((dh, r["id"]))
            if updates:
                conn.executemany("UPDATE reports SET image_dhash = ? WHERE id = ?", updates)
    except Exception:
        pass


def _get_neural_ai_pipe() -> tuple[Any, Any]:
    """Lazy-load pure-PyTorch ViT-B/16 AI-vs-Real detector from weights/ai_detector.safetensors (if present)."""
    global _NEURAL_MODEL, _NEURAL_TRANSFORM, _NEURAL_LOAD_FAILED
    if _NEURAL_MODEL is not None:
        return _NEURAL_MODEL, _NEURAL_TRANSFORM
    if _NEURAL_LOAD_FAILED or os.getenv("DISABLE_NEURAL_AI_DETECTOR", "") == "1":
        return None, None
    if not NEURAL_AI_WEIGHTS_PATH.exists():
        return None, None
    with _NEURAL_LOCK:
        if _NEURAL_MODEL is not None:
            return _NEURAL_MODEL, _NEURAL_TRANSFORM
        try:
            import torch
            import torch.nn as nn
            from safetensors.torch import load_file
            from torchvision import models, transforms

            sd = load_file(str(NEURAL_AI_WEIGHTS_PATH))
            vit = models.vit_b_16(weights=None)
            vit.heads = nn.Linear(768, 2)
            tv_sd = {
                "class_token": sd["vit.embeddings.cls_token"],
                "encoder.pos_embedding": sd["vit.embeddings.position_embeddings"],
                "conv_proj.weight": sd["vit.embeddings.patch_embeddings.projection.weight"],
                "conv_proj.bias": sd["vit.embeddings.patch_embeddings.projection.bias"],
                "encoder.ln.weight": sd["vit.layernorm.weight"],
                "encoder.ln.bias": sd["vit.layernorm.bias"],
                "heads.weight": sd["classifier.weight"],
                "heads.bias": sd["classifier.bias"],
            }
            for i in range(12):
                p = f"vit.encoder.layer.{i}."
                t = f"encoder.layers.encoder_layer_{i}."
                tv_sd[t + "ln_1.weight"] = sd[p + "layernorm_before.weight"]
                tv_sd[t + "ln_1.bias"] = sd[p + "layernorm_before.bias"]
                tv_sd[t + "ln_2.weight"] = sd[p + "layernorm_after.weight"]
                tv_sd[t + "ln_2.bias"] = sd[p + "layernorm_after.bias"]
                tv_sd[t + "self_attention.in_proj_weight"] = torch.cat([
                    sd[p + "attention.attention.query.weight"],
                    sd[p + "attention.attention.key.weight"],
                    sd[p + "attention.attention.value.weight"],
                ], dim=0)
                tv_sd[t + "self_attention.in_proj_bias"] = torch.cat([
                    sd[p + "attention.attention.query.bias"],
                    sd[p + "attention.attention.key.bias"],
                    sd[p + "attention.attention.value.bias"],
                ], dim=0)
                tv_sd[t + "self_attention.out_proj.weight"] = sd[p + "attention.output.dense.weight"]
                tv_sd[t + "self_attention.out_proj.bias"] = sd[p + "attention.output.dense.bias"]
                tv_sd[t + "mlp.0.weight"] = sd[p + "intermediate.dense.weight"]
                tv_sd[t + "mlp.0.bias"] = sd[p + "intermediate.dense.bias"]
                tv_sd[t + "mlp.3.weight"] = sd[p + "output.dense.weight"]
                tv_sd[t + "mlp.3.bias"] = sd[p + "output.dense.bias"]
            vit.load_state_dict(tv_sd, strict=True)
            vit.eval()
            _NEURAL_MODEL = vit
            _NEURAL_TRANSFORM = transforms.Compose([
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
            return _NEURAL_MODEL, _NEURAL_TRANSFORM
        except Exception:
            _NEURAL_LOAD_FAILED = True
            return None, None


def warm_up_neural_ai_detector() -> None:
    """Pre-load the pure-PyTorch ViT AI detector in background if local weights are present."""
    try:
        _get_neural_ai_pipe()
    except Exception:
        pass


def run_neural_ai_detector(img_bgr: np.ndarray) -> dict[str, Any]:
    """Run local pure-PyTorch ViT-B/16 AI-vs-Real classifier if weights/ai_detector.safetensors is installed."""
    model, tf = _get_neural_ai_pipe()
    if model is None or tf is None:
        return {"ran": False, "ai_prob": 0.0, "ai_pct": 0.0, "label": "", "model": NEURAL_AI_MODEL_ID}
    try:
        import torch

        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        x = tf(Image.fromarray(rgb)).unsqueeze(0)
        with _NEURAL_LOCK, torch.inference_mode():
            probs = torch.softmax(model(x), dim=-1)[0]
        real_prob = float(probs[0])
        ai_prob = float(probs[1])
        return {
            "ran": True,
            "ai_prob": round(ai_prob, 4),
            "ai_pct": round(ai_prob * 100.0, 1),
            "real_pct": round(real_prob * 100.0, 1),
            "label": f"AI {ai_prob * 100:.1f}% / Real {real_prob * 100:.1f}%",
            "model": NEURAL_AI_MODEL_ID,
        }
    except Exception as exc:
        return {"ran": False, "ai_prob": 0.0, "ai_pct": 0.0, "label": str(exc)[:80], "model": NEURAL_AI_MODEL_ID}


def _check_stripped_ai_container(media_path: Path | None, exif: dict[str, Any]) -> dict[str, Any]:
    """Check JPEG/PNG structural markers characteristic of metadata-stripped web AI exports (e.g. ChatGPT/Gemini)."""
    out = {"progressive_stripped": False, "no_icc": False, "summary": ""}
    if media_path is None or not media_path.exists():
        return out
    try:
        with Image.open(media_path) as pim:
            fmt = (pim.format or "").upper()
            info = pim.info or {}
            has_icc = "icc_profile" in info
            is_prog = bool(info.get("progressive") or info.get("progression"))
            has_cam = bool(exif.get("make") or exif.get("model"))
            if fmt == "JPEG" and is_prog and not has_icc and not has_cam:
                out["progressive_stripped"] = True
                out["no_icc"] = True
                out["summary"] = "Stripped progressive JPEG with no camera EXIF or ICC profile (typical of ChatGPT/Gemini/web AI export)"
    except Exception:
        pass
    return out


def find_similar_existing_report(
    dhash_hex: str,
    current_sha256: str,
    current_report_id: str | None = None,
    max_dist: int = 12,
) -> dict[str, Any] | None:
    """Compare perceptual dHash against previously stored reports to catch edited/re-uploaded duplicates."""
    if not dhash_hex:
        return None
    backfill_report_dhashes()
    best: dict[str, Any] | None = None
    best_dist = max_dist + 1
    try:
        with db_session() as conn:
            rows = conn.execute(
                """
                SELECT id, media_sha256, image_dhash, plate, status, created_at
                FROM reports
                WHERE image_dhash IS NOT NULL AND image_dhash != ''
                ORDER BY created_at DESC LIMIT 200
                """
            ).fetchall()
        for r in rows:
            if current_report_id and r["id"] == current_report_id:
                continue
            if r["media_sha256"] and r["media_sha256"] == current_sha256:
                continue  # Exact same file is handled by SHA-256 cache, not treated as an edited tamper
            dist = hamming_distance_hex(dhash_hex, r["image_dhash"])
            if dist <= max_dist and dist < best_dist:
                best_dist = dist
                best = {
                    "report_id": r["id"],
                    "plate": r["plate"],
                    "distance": dist,
                    "similarity_pct": round((1.0 - dist / 64.0) * 100.0, 1),
                    "created_at": r["created_at"],
                }
    except Exception:
        return None
    return best


def detect_ai_or_edited_image(
    *,
    img_bgr: np.ndarray,
    media_path: Path | None = None,
    raw_bytes: bytes | None = None,
    exif: dict[str, Any] | None = None,
    ela: dict[str, Any] | None = None,
    ocr_texts: list[str] | None = None,
    client_metadata_hint: str = "",
    filename: str = "",
    current_sha256: str = "",
    current_report_id: str | None = None,
    is_video: bool = False,
) -> dict[str, Any]:
    """Run full AI-generated & AI-edited image forensics and return blocking verdict."""
    threshold = int(os.getenv("AI_SCORE_BLOCK_THRESHOLD", str(AI_SCORE_BLOCK_THRESHOLD)))
    exif = exif or {}
    ela = ela or {}

    meta = inspect_metadata_for_ai(
        media_path=media_path if not is_video else None,
        raw_bytes=raw_bytes if not is_video else None,
        client_metadata_hint=client_metadata_hint,
        filename=filename,
    )
    overlay = detect_digital_overlay(img_bgr)
    noise = compute_noise_inconsistency(img_bgr)
    spec = compute_fft_and_chroma_forensics(img_bgr)
    watermark_hits = check_ocr_ai_watermarks(ocr_texts or [])
    dhash_hex = compute_dhash(img_bgr)
    similar_rep = (
        find_similar_existing_report(dhash_hex, current_sha256, current_report_id=current_report_id)
        if not is_video and current_sha256
        else None
    )
    neural = (
        run_neural_ai_detector(img_bgr)
        if not meta["is_ai_generated"] and not meta["is_ai_edited"]
        else {"ran": False, "ai_prob": 0.0, "ai_pct": 0.0, "label": "", "model": NEURAL_AI_MODEL_ID}
    )

    ai_score = 0
    reasons: list[str] = []
    is_ai_gen = bool(meta["is_ai_generated"])
    is_ai_edit = bool(meta["is_ai_edited"])
    ai_source = meta["primary_source"] or ""

    # 0. Pretrained Neural ViT AI-vs-Real detector (catches metadata-stripped ChatGPT / Gemini / Midjourney / SD!)
    if neural.get("ran"):
        n_prob = float(neural.get("ai_prob", 0.0))
        if n_prob >= 0.72:
            ai_score = max(ai_score, int(round(n_prob * 100)))
            is_ai_gen = True
            ai_source = ai_source or f"Neural AI Detector ({neural.get('ai_pct', 0)}%)"
            reasons.append(
                f"Neural AI-image detector flagged synthetic/ChatGPT/Gemini origin ({neural.get('ai_pct', 0)}% AI — {neural.get('label', '')})"
            )
        elif n_prob >= 0.55:
            ai_score += int(round(n_prob * 65))
            is_ai_edit = True
            ai_source = ai_source or "Neural AI Detector"
            reasons.append(
                f"Neural AI detector found elevated synthetic likelihood ({neural.get('ai_pct', 0)}% AI)"
            )

    # 1. Explicit AI Generator / AI Editor / C2PA metadata -> instant decisive block
    if is_ai_gen:
        ai_score = max(ai_score, 98)
        reasons.append(f"AI generator metadata detected: {ai_source or 'AI tool signature'}")
    elif is_ai_edit:
        ai_score = max(ai_score, 95)
        reasons.append(f"AI editor metadata detected: {ai_source or 'Generative editing tool'}")

    if meta["has_c2pa_manifest"] and not (is_ai_gen or is_ai_edit):
        ai_score = max(ai_score, 62)
        is_ai_edit = True
        ai_source = ai_source or "C2PA Content Credentials"
        reasons.append("C2PA Content Credentials manifest present (verify non-synthetic origin)")

    if meta["has_photo_editor"]:
        ai_score += 28
        reasons.append(f"Photo editing software tag detected: {meta['primary_source']}")

    # 2. OCR watermark / "Fake Number Plate" / AI label inside image
    if watermark_hits:
        for wh in watermark_hits:
            reasons.append(wh)
        if any("AI watermark" in w for w in watermark_hits):
            ai_score = max(ai_score, 95)
            is_ai_gen = True
            ai_source = ai_source or "Visible AI Watermark / Label"
        else:
            ai_score += 42
            is_ai_edit = True
            ai_source = ai_source or "Edited Annotation Label"

    # 3. Digital graphic overlay / annotation box / arrow (skip for real dashcam/WhatsApp videos with caption overlays)
    if (not is_video) and overlay["overlay_detected"]:
        ai_score += 42
        is_ai_edit = True
        reasons.append(
            f"Digital graphic overlay / annotation edit detected (vivid {overlay['vivid_pct']:.2f}%, red block {overlay['max_red_pct']:.2f}%)"
        )

    # 4. Near-duplicate edited image vs existing submission
    if similar_rep:
        ai_score = max(ai_score, 78)
        is_ai_edit = True
        ai_source = ai_source or f"Edited copy of {similar_rep['report_id']}"
        reasons.append(
            f"Image closely matches existing report {similar_rep['report_id']} ({similar_rep['similarity_pct']}% similar) with different file hash — possible edited image"
        )

    # 5. JPEG ELA splicing / tamper hotspot
    if ela.get("tamper_suspected"):
        ai_score += 32
        is_ai_edit = True
        reasons.append(ela.get("summary", "ELA splicing / tamper hotspot detected"))

    # 6. High-frequency noise residual inconsistency (smooth indoor walls/ceilings naturally vary, so keep mild without ELA tamper)
    if noise["inconsistent"]:
        ai_score += 20 if ela.get("tamper_suspected") else 12
        reasons.append(
            f"Inconsistent sensor noise residual across image regions (CV={noise['noise_cv']}, ratio={noise['p95_p25']}x)"
        )

    # 7. Latent chroma-to-luma high-frequency ratio + FFT periodic spike (runs on BOTH photo & video frames!)
    if spec["luma_hf"] >= 6.5:
        if spec["chroma_luma_ratio"] >= 0.145:
            ai_score += 28
            reasons.append(
                f"Elevated chroma/luma high-frequency ratio ({spec['chroma_luma_ratio']:.3f}) typical of AI-generated / edited media"
            )
            if spec["fft_spike_ratio"] >= 2.20:
                ai_score += 24
                reasons.append(f"Periodic FFT upsampling spikes detected ({spec['fft_spike_ratio']:.2f})")
        elif spec["chroma_luma_ratio"] >= 0.110 and spec["fft_spike_ratio"] >= 1.60:
            ai_score += 20
            reasons.append(
                f"Synthetic frequency spectrum & chroma signature (c/y={spec['chroma_luma_ratio']:.3f}, FFT spike={spec['fft_spike_ratio']:.2f})"
            )
        elif spec["fft_spike_ratio"] >= 2.20:
            ai_score += 18
            reasons.append(f"Periodic FFT upsampling spikes detected ({spec['fft_spike_ratio']:.2f})")

    # 7b. Metadata-stripped progressive JPEG check (typical of ChatGPT / Gemini / web AI re-exports)
    container_info = _check_stripped_ai_container(media_path if not is_video else None, exif)
    if container_info["progressive_stripped"] and spec["fft_spike_ratio"] >= 1.42:
        ai_score += 36
        is_ai_edit = True
        ai_source = ai_source or "Stripped AI Web Export"
        reasons.append(container_info["summary"])

    # 8. Missing camera EXIF (weak supporting signal only; never blocks a genuine image by itself)
    if not is_video and not (exif.get("has_exif") and (exif.get("make") or exif.get("model"))):
        ai_score += 8
        if exif.get("is_likely_screenshot"):
            ai_score += 20
            reasons.append("Screenshot detected (missing camera EXIF + screenshot aspect/format)")

    ai_score = max(0, min(100, int(round(ai_score))))
    blocked = bool(is_ai_gen or ai_score >= threshold)
    is_ai_image = blocked or is_ai_edit

    if is_ai_gen:
        ai_label = f"AI-Generated Image Detected ({ai_source})" if ai_source else "AI-Generated Image Detected"
    elif blocked and is_ai_edit:
        ai_label = f"AI-Edited / Tampered Image Detected ({ai_source})" if ai_source else "AI-Edited / Tampered Image Detected"
    elif blocked:
        ai_label = f"AI / Manipulated Image Blocked (AI Score {ai_score}/100)"
    elif is_ai_edit:
        ai_label = "Possible Minor Editing Detected — Verify"
    else:
        ai_label = "Authentic Camera Media (Passed AI Check)"

    if not reasons:
        reasons.append("No AI-generator metadata, C2PA markers, overlays, or tampering anomalies found")

    return {
        "ai_score": ai_score,
        "threshold": threshold,
        "is_ai_image": bool(blocked),
        "is_ai_generated": bool(is_ai_gen),
        "is_ai_edited": bool(is_ai_edit),
        "submission_blocked": bool(blocked),
        "ai_label": ai_label,
        "ai_source": ai_source or ("Forensic Check" if blocked else "None"),
        "reasons": reasons,
        "metadata_hits": [f"{h['provider']} ({h['token']})" for h in meta["hits"]],
        "metadata_tags": meta["tags"],
        "overlay_detected": bool(overlay["overlay_detected"]),
        "similar_report": similar_rep,
        "image_dhash": dhash_hex,
        "signals": {
            "overlay": overlay,
            "noise": noise,
            "spectrum": spec,
            "neural": neural,
            "ela_tamper": bool(ela.get("tamper_suspected")),
            "watermark_hits": watermark_hits,
        },
    }
