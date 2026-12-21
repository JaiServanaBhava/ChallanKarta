"""Scalable Dual-Thread-Per-Device V2V Blind-Spot & Cross-Traffic Collision Engine.

Smart automotive alert rules (zero nuisance beeps on highways!):
  - Vehicles riding in the SAME direction on a highway/road -> SILENT
  - Vehicles riding BESIDE you in an adjacent lane -> SILENT
  - Opposite carriageway traffic not in your lane -> SILENT
  - Stationary/parked vehicles or vehicles moving away -> SILENT
  - Crossing / blind-spot traffic approaching from LEFT or RIGHT on an intersecting
    path (computed via real CPA / Time-to-Collision vectors) -> BEEPS with side alert!
  - Tight head-on / squeeze-merge in the EXACT same lane (d_cpa <= 3.2m, t_cpa <= 3.5s) -> BEEPS!
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from .geo import haversine_meters

PROXIMITY_ZONE_M = 1000.0        # 1 km outer visibility zone (names shown inside 1 km; NO beep just for distance!)
CROSS_ALERT_MAX_DIST_M = 280.0   # Max distance to emit a cross-traffic / blind-spot beep
NEAR_ZONE_M = 600.0
DANGER_CLOSE_M = 250.0
CRITICAL_M = 50.0
APPROACH_CRASH_M = 150.0
BEACON_TTL_SECONDS = 180.0
MAX_ACTIVE_DEVICES = 128

# Blind-spot / cross-traffic physics thresholds
MIN_MOVING_KMH = 5.0             # Below 5 km/h (~1.4 m/s) considered stationary
SAME_DIR_ANGLE_DEG = 32.0        # Heading diff <= 32° = same highway/parallel flow (SILENT unless cutting into lane)
OPP_DIR_ANGLE_DEG = 148.0        # Heading diff >= 148° = opposite carriageway (SILENT unless exact same lane head-on)
CROSS_TTC_CRITICAL_S = 3.0       # <= 3.0s to collision point -> URGENT SIREN
CROSS_TTC_WARNING_S = 6.0        # <= 6.0s to collision point -> WARNING BEEP
CROSS_TTC_CAUTION_S = 10.0       # <= 10.0s to collision point -> GENTLE BLIND-SPOT BEEP
CROSS_CPA_CRITICAL_M = 10.0
CROSS_CPA_WARNING_M = 16.0
CROSS_CPA_CAUTION_M = 22.0
SAME_LANE_CPA_M = 3.2            # Only beep same/opposite flow if literally colliding in same lane!

# Flood / burst protection per device so one fast sender cannot starve 5+ other devices
MIN_BEACON_INTERVAL_S = 0.35
BURST_WINDOW_S = 2.0
MAX_BURST_PER_WINDOW = 6


def _angle_diff_deg(a: float, b: float) -> float:
    """Smallest angular difference (0..180°) between two compass headings."""
    d = abs((a - b) % 360.0)
    return 360.0 - d if d > 180.0 else d


def _bearing_deg(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compass bearing (0°=North, 90°=East) from point 1 to point 2."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lng2 - lng1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _local_xy_meters(lat0: float, lng0: float, lat1: float, lng1: float) -> tuple[float, float]:
    """Convert (lat1, lng1) into local tangent-plane (east_m, north_m) relative to (lat0, lng0)."""
    mean_lat = math.radians((lat0 + lat1) * 0.5)
    east = (lng1 - lng0) * 111320.0 * max(0.01, math.cos(mean_lat))
    north = (lat1 - lat0) * 110540.0
    return east, north


def _velocity_vec(speed_kmh: float, heading_deg: float) -> tuple[float, float]:
    """Convert compass speed/heading into (vx_east_mps, vy_north_mps)."""
    v = max(0.0, float(speed_kmh)) / 3.6
    rad = math.radians(heading_deg % 360.0)
    return v * math.sin(rad), v * math.cos(rad)


def _side_label(rel_bearing: float) -> str:
    """Map peer bearing relative to own heading (0°=front, 90°=right, 270°=left) into readable side tag."""
    rb = rel_bearing % 360.0
    if 25.0 <= rb < 65.0:
        return "FRONT_RIGHT"
    if 65.0 <= rb < 115.0:
        return "RIGHT"
    if 115.0 <= rb < 155.0:
        return "REAR_RIGHT"
    if 205.0 <= rb < 245.0:
        return "REAR_LEFT"
    if 245.0 <= rb < 295.0:
        return "LEFT"
    if 295.0 <= rb < 335.0:
        return "FRONT_LEFT"
    if rb >= 335.0 or rb < 25.0:
        return "FRONT"
    return "REAR"


def _side_short(side: str) -> str:
    if "LEFT" in side:
        return "LEFT"
    if "RIGHT" in side:
        return "RIGHT"
    if side == "FRONT":
        return "AHEAD"
    return "BEHIND"


def evaluate_peer_threat(
    *,
    self_lat: float,
    self_lng: float,
    self_speed_kmh: float,
    self_heading_deg: float,
    peer_lat: float,
    peer_lng: float,
    peer_speed_kmh: float,
    peer_heading_deg: float,
    peer_label: str = "Nearby Vehicle",
    fallback_closing_mps: float = 0.0,
) -> dict[str, Any]:
    """Compute real CPA / Time-to-Collision & LEFT/RIGHT blind-spot threat status for one peer.

    Guarantees ZERO nuisance beeps when:
      - vehicles travel straight in the same direction on a highway
      - vehicles ride beside each other in adjacent lanes
      - vehicles pass in opposite carriageways without sharing a lane
      - vehicles are stationary/parked or moving apart
    """
    dist_m = round(haversine_meters(self_lat, self_lng, peer_lat, peer_lng), 1)
    if dist_m > PROXIMITY_ZONE_M:
        return {
            "should_beep": False,
            "alert_level": "CLEAR",
            "threat_reason": "FAR",
            "side": "FAR",
            "side_short": "",
            "is_cross_traffic": False,
            "heading_diff_deg": 0.0,
            "lateral_m": round(dist_m, 1),
            "t_cpa_s": None,
            "d_cpa_m": round(dist_m, 1),
            "closing_speed_mps": 0.0,
            "approaching": False,
            "crash_imminent": False,
            "collision_alert": False,
            "caution_alert": False,
            "beep_interval_ms": 0,
            "beep_count": 0,
            "alert_message": "",
            "ui_status": "Far (>1 km)",
        }

    east_m, north_m = _local_xy_meters(self_lat, self_lng, peer_lat, peer_lng)
    bearing_to_peer = _bearing_deg(self_lat, self_lng, peer_lat, peer_lng)
    rel_bearing = (bearing_to_peer - self_heading_deg + 360.0) % 360.0
    side = _side_label(rel_bearing)
    side_dir = _side_short(side)

    # Perpendicular distance from peer to my lane axis & forward distance along my heading
    h1_rad = math.radians(self_heading_deg % 360.0)
    fwd_m = east_m * math.sin(h1_rad) + north_m * math.cos(h1_rad)
    lat_m = abs(east_m * math.cos(h1_rad) - north_m * math.sin(h1_rad))

    heading_diff = round(_angle_diff_deg(self_heading_deg, peer_heading_deg), 1)
    is_cross_angle = SAME_DIR_ANGLE_DEG < heading_diff < OPP_DIR_ANGLE_DEG
    is_same_dir = heading_diff <= SAME_DIR_ANGLE_DEG
    is_opp_dir = heading_diff >= OPP_DIR_ANGLE_DEG

    # Both stationary / parked -> ALWAYS silent!
    self_moving = self_speed_kmh >= MIN_MOVING_KMH
    peer_moving = peer_speed_kmh >= MIN_MOVING_KMH
    if not self_moving and not peer_moving:
        return {
            "should_beep": False,
            "alert_level": "CLEAR",
            "threat_reason": "STATIONARY",
            "side": side,
            "side_short": side_dir,
            "is_cross_traffic": False,
            "heading_diff_deg": heading_diff,
            "lateral_m": round(lat_m, 1),
            "t_cpa_s": None,
            "d_cpa_m": round(dist_m, 1),
            "closing_speed_mps": 0.0,
            "approaching": False,
            "crash_imminent": False,
            "collision_alert": False,
            "caution_alert": False,
            "beep_interval_ms": 0,
            "beep_count": 0,
            "alert_message": "",
            "ui_status": "Stationary — Silent",
        }

    # Closest Point of Approach (CPA) using both velocity vectors
    vx1, vy1 = _velocity_vec(self_speed_kmh, self_heading_deg)
    vx2, vy2 = _velocity_vec(peer_speed_kmh, peer_heading_deg)
    rvx, rvy = vx2 - vx1, vy2 - vy1
    rv_sq = rvx * rvx + rvy * rvy
    dot = east_m * rvx + north_m * rvy

    if rv_sq < 0.25:
        # Essentially identical velocity vector (cruising together on highway / beside each other!)
        return {
            "should_beep": False,
            "alert_level": "CLEAR",
            "threat_reason": "BESIDE_SAFE" if abs(fwd_m) <= 25.0 else "SAME_DIRECTION_FLOW",
            "side": side,
            "side_short": side_dir,
            "is_cross_traffic": False,
            "heading_diff_deg": heading_diff,
            "lateral_m": round(lat_m, 1),
            "t_cpa_s": None,
            "d_cpa_m": round(dist_m, 1),
            "closing_speed_mps": 0.0,
            "approaching": False,
            "crash_imminent": False,
            "collision_alert": False,
            "caution_alert": False,
            "beep_interval_ms": 0,
            "beep_count": 0,
            "alert_message": "",
            "ui_status": "Riding beside — Silent" if abs(fwd_m) <= 25.0 else "Same highway flow — Silent",
        }

    t_cpa = -dot / rv_sq
    closing_mps = round(-dot / max(0.5, dist_m), 2)
    if t_cpa <= 0.05 or closing_mps < 0.5:
        # Vehicles are diverging / already passed each other -> ALWAYS silent!
        return {
            "should_beep": False,
            "alert_level": "CLEAR",
            "threat_reason": "RECEDING",
            "side": side,
            "side_short": side_dir,
            "is_cross_traffic": False,
            "heading_diff_deg": heading_diff,
            "lateral_m": round(lat_m, 1),
            "t_cpa_s": 0.0,
            "d_cpa_m": round(dist_m, 1),
            "closing_speed_mps": max(0.0, closing_mps),
            "approaching": False,
            "crash_imminent": False,
            "collision_alert": False,
            "caution_alert": False,
            "beep_interval_ms": 0,
            "beep_count": 0,
            "alert_message": "",
            "ui_status": "Moving away / Passed — Silent",
        }

    cpa_x = east_m + rvx * t_cpa
    cpa_y = north_m + rvy * t_cpa
    d_cpa = math.hypot(cpa_x, cpa_y)
    t_cpa_r = round(t_cpa, 1)
    d_cpa_r = round(d_cpa, 1)

    # Rule A: Same-direction highway traffic (straight ahead, following, or riding beside) -> SILENT!
    # Only alert if literally squeezing into the EXACT same spot (d_cpa <= 3.2m & t_cpa <= 3.5s & closing fast)
    if is_same_dir:
        tight_squeeze = (
            d_cpa <= SAME_LANE_CPA_M
            and t_cpa <= 3.5
            and dist_m <= 80.0
            and closing_mps >= 3.0
            and lat_m <= 4.0
        )
        if not tight_squeeze:
            status_txt = "Riding beside — Silent" if abs(fwd_m) <= 25.0 and lat_m <= 18.0 else "Same highway flow — Silent"
            return {
                "should_beep": False,
                "alert_level": "CLEAR",
                "threat_reason": "BESIDE_SAFE" if abs(fwd_m) <= 25.0 else "SAME_DIRECTION_FLOW",
                "side": side,
                "side_short": side_dir,
                "is_cross_traffic": False,
                "heading_diff_deg": heading_diff,
                "lateral_m": round(lat_m, 1),
                "t_cpa_s": t_cpa_r,
                "d_cpa_m": d_cpa_r,
                "closing_speed_mps": closing_mps,
                "approaching": False,
                "crash_imminent": False,
                "collision_alert": False,
                "caution_alert": False,
                "beep_interval_ms": 0,
                "beep_count": 0,
                "alert_message": "",
                "ui_status": status_txt,
            }
        # Rare tight rear-end / lane-merge danger
        return {
            "should_beep": True,
            "alert_level": "CROSS_CRITICAL",
            "threat_reason": "SAME_LANE_CUT_IN",
            "side": side,
            "side_short": side_dir,
            "is_cross_traffic": False,
            "heading_diff_deg": heading_diff,
            "lateral_m": round(lat_m, 1),
            "t_cpa_s": t_cpa_r,
            "d_cpa_m": d_cpa_r,
            "closing_speed_mps": closing_mps,
            "approaching": True,
            "crash_imminent": True,
            "collision_alert": True,
            "caution_alert": True,
            "beep_interval_ms": 550,
            "beep_count": 3,
            "alert_message": f"🚨 SAME-LANE DANGER! {peer_label} closing fast ({dist_m}m, {t_cpa_r}s) — BRAKE!",
            "ui_status": f"Same-lane danger ({t_cpa_r}s)",
        }

    # Rule B: Opposite-direction traffic on divided highway / adjacent lane -> SILENT!
    # Only alert if head-on inside the EXACT same lane (lateral <= 3.2m & d_cpa <= 3.2m & t_cpa <= 4.0s)
    if is_opp_dir:
        head_on = (
            lat_m <= SAME_LANE_CPA_M
            and d_cpa <= SAME_LANE_CPA_M
            and t_cpa <= 4.0
            and fwd_m > 0.0
            and dist_m <= 140.0
        )
        if not head_on:
            return {
                "should_beep": False,
                "alert_level": "CLEAR",
                "threat_reason": "OPPOSITE_LANE_SAFE",
                "side": side,
                "side_short": side_dir,
                "is_cross_traffic": False,
                "heading_diff_deg": heading_diff,
                "lateral_m": round(lat_m, 1),
                "t_cpa_s": t_cpa_r,
                "d_cpa_m": d_cpa_r,
                "closing_speed_mps": closing_mps,
                "approaching": False,
                "crash_imminent": False,
                "collision_alert": False,
                "caution_alert": False,
                "beep_interval_ms": 0,
                "beep_count": 0,
                "alert_message": "",
                "ui_status": "Opposite lane — Silent",
            }
        return {
            "should_beep": True,
            "alert_level": "CROSS_CRITICAL",
            "threat_reason": "HEAD_ON_SAME_LANE",
            "side": "FRONT",
            "side_short": "AHEAD",
            "is_cross_traffic": False,
            "heading_diff_deg": heading_diff,
            "lateral_m": round(lat_m, 1),
            "t_cpa_s": t_cpa_r,
            "d_cpa_m": d_cpa_r,
            "closing_speed_mps": closing_mps,
            "approaching": True,
            "crash_imminent": True,
            "collision_alert": True,
            "caution_alert": True,
            "beep_interval_ms": 550,
            "beep_count": 3,
            "alert_message": f"🚨 HEAD-ON IN SAME LANE! {peer_label} ahead {dist_m}m ({t_cpa_r}s) — SWERVE / BRAKE!",
            "ui_status": f"Head-on threat ({t_cpa_r}s)",
        }

    # Rule C: CROSS-TRAFFIC / BLIND-SPOT APPROACH (coming from LEFT or RIGHT at 32°–148°!)
    if is_cross_angle and dist_m <= CROSS_ALERT_MAX_DIST_M and peer_moving:
        arrow = "← LEFT" if side_dir == "LEFT" else ("RIGHT →" if side_dir == "RIGHT" else side_dir)
        # Critical intersecting collision imminent
        if t_cpa <= CROSS_TTC_CRITICAL_S and d_cpa <= CROSS_CPA_CRITICAL_M:
            return {
                "should_beep": True,
                "alert_level": "CROSS_CRITICAL",
                "threat_reason": f"CROSS_TRAFFIC_{side_dir}",
                "side": side,
                "side_short": side_dir,
                "is_cross_traffic": True,
                "heading_diff_deg": heading_diff,
                "lateral_m": round(lat_m, 1),
                "t_cpa_s": t_cpa_r,
                "d_cpa_m": d_cpa_r,
                "closing_speed_mps": closing_mps,
                "approaching": True,
                "crash_imminent": True,
                "collision_alert": True,
                "caution_alert": True,
                "beep_interval_ms": 550,
                "beep_count": 3,
                "alert_message": f"🚨 BLIND-SPOT CRASH ({arrow})! {peer_label} crossing in {t_cpa_r}s ({dist_m}m) — BRAKE NOW!",
                "ui_status": f"CROSSING {side_dir} ({t_cpa_r}s)!",
            }
        # Warning: crossing from left/right within 6 seconds
        if t_cpa <= CROSS_TTC_WARNING_S and d_cpa <= CROSS_CPA_WARNING_M:
            return {
                "should_beep": True,
                "alert_level": "CROSS_WARNING",
                "threat_reason": f"CROSS_TRAFFIC_{side_dir}",
                "side": side,
                "side_short": side_dir,
                "is_cross_traffic": True,
                "heading_diff_deg": heading_diff,
                "lateral_m": round(lat_m, 1),
                "t_cpa_s": t_cpa_r,
                "d_cpa_m": d_cpa_r,
                "closing_speed_mps": closing_mps,
                "approaching": True,
                "crash_imminent": False,
                "collision_alert": True,
                "caution_alert": True,
                "beep_interval_ms": 1000,
                "beep_count": 2,
                "alert_message": f"⚠ {arrow} CROSS-TRAFFIC! {peer_label} approaching from {side_dir} ({dist_m}m, ~{t_cpa_r}s)",
                "ui_status": f"Blind-spot {side_dir} ({t_cpa_r}s)",
            }
        # Caution: blind-spot side approach within 10 seconds
        if t_cpa <= CROSS_TTC_CAUTION_S and d_cpa <= CROSS_CPA_CAUTION_M:
            return {
                "should_beep": True,
                "alert_level": "BLIND_SPOT_CAUTION",
                "threat_reason": f"CROSS_TRAFFIC_{side_dir}",
                "side": side,
                "side_short": side_dir,
                "is_cross_traffic": True,
                "heading_diff_deg": heading_diff,
                "lateral_m": round(lat_m, 1),
                "t_cpa_s": t_cpa_r,
                "d_cpa_m": d_cpa_r,
                "closing_speed_mps": closing_mps,
                "approaching": True,
                "crash_imminent": False,
                "collision_alert": False,
                "caution_alert": True,
                "beep_interval_ms": 2000,
                "beep_count": 1,
                "alert_message": f"⚠ Blind-spot approach from {side_dir}: {peer_label} ({dist_m}m, ~{t_cpa_r}s)",
                "ui_status": f"Caution {side_dir} ({t_cpa_r}s)",
            }

    # Wide miss or too far away in time/distance -> SILENT!
    return {
        "should_beep": False,
        "alert_level": "CLEAR",
        "threat_reason": "SAFE_MISS",
        "side": side,
        "side_short": side_dir,
        "is_cross_traffic": False,
        "heading_diff_deg": heading_diff,
        "lateral_m": round(lat_m, 1),
        "t_cpa_s": t_cpa_r,
        "d_cpa_m": d_cpa_r,
        "closing_speed_mps": closing_mps,
        "approaching": False,
        "crash_imminent": False,
        "collision_alert": False,
        "caution_alert": False,
        "beep_interval_ms": 0,
        "beep_count": 0,
        "alert_message": "",
        "ui_status": f"Safe clearance ({d_cpa_r}m) — Silent",
    }


def classify_proximity_alert(
    nearest_m: float | None,
    closest_label: str = "Nearby Vehicle",
    *,
    approaching: bool = False,
    closing_speed_mps: float = 0.0,
) -> dict[str, Any]:
    """Legacy-safe helper kept for compatibility — does NOT beep without a real collision threat."""
    return {
        "should_beep": False,
        "alert_level": "CLEAR",
        "threat_reason": "SAFE_NO_VECTOR",
        "side": "CLEAR",
        "side_short": "",
        "is_cross_traffic": False,
        "proximity_alert": False,
        "collision_alert": False,
        "caution_alert": False,
        "crash_imminent": False,
        "approaching": False,
        "beep_interval_ms": 0,
        "beep_count": 0,
        "alert_message": "",
        "t_cpa_s": None,
        "d_cpa_m": None,
        "heading_diff_deg": 0.0,
        "lateral_m": None,
    }


@dataclass
class _DeviceWorkerPair:
    """Pairs a DeviceSessionThread and a LocationStreamThread with flood protection for a single device."""

    device_id: str
    registry_lock: threading.Lock
    peers_ref: dict[str, dict[str, Any]]
    loc_queue: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=8))
    device_queue: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=8))
    stop_event: threading.Event = field(default_factory=threading.Event)
    latest_snapshot: dict[str, Any] = field(default_factory=dict)
    latest_eval: dict[str, Any] = field(default_factory=dict)
    last_seen_ts: float = field(default_factory=time.time)
    last_ingest_mono: float = 0.0
    burst_times: deque[float] = field(default_factory=lambda: deque(maxlen=MAX_BURST_PER_WINDOW + 2))
    prev_peer_dist: dict[str, tuple[float, float]] = field(default_factory=dict)
    trail: deque[dict[str, float]] = field(default_factory=lambda: deque(maxlen=15))
    device_thread: threading.Thread | None = None
    location_thread: threading.Thread | None = None
    _state_cond: threading.Condition = field(default_factory=threading.Condition)

    def start(self) -> None:
        short = self.device_id[-12:]
        self.device_thread = threading.Thread(
            target=self._run_device_thread,
            name=f"V2V-Device-{short}",
            daemon=True,
        )
        self.location_thread = threading.Thread(
            target=self._run_location_thread,
            name=f"V2V-Loc-{short}",
            daemon=True,
        )
        self.device_thread.start()
        self.location_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        for q in (self.loc_queue, self.device_queue):
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(None)
                except Exception:
                    pass
        with self._state_cond:
            self._state_cond.notify_all()

    def _run_device_thread(self) -> None:
        """Device thread: owns session metadata and keepalive state."""
        while not self.stop_event.is_set():
            try:
                cmd = self.device_queue.get(timeout=5.0)
            except queue.Empty:
                continue
            if cmd is None or self.stop_event.is_set():
                break
            _seq, dev_meta = cmd
            now_ts = time.time()
            self.last_seen_ts = now_ts
            with self.registry_lock:
                cur = self.peers_ref.get(self.device_id, {})
                cur.update(dev_meta)
                cur["updated_ts"] = now_ts
                cur["device_thread"] = threading.current_thread().name
                cur["device_thread_ident"] = threading.get_ident()
                self.peers_ref[self.device_id] = cur

    def _run_location_thread(self) -> None:
        """Location thread: consumes GPS frames, measures closing velocity, and evaluates proximity."""
        while not self.stop_event.is_set():
            try:
                item = self.loc_queue.get(timeout=5.0)
            except queue.Empty:
                continue
            if item is None or self.stop_event.is_set():
                break

            # Coalesce any queued newer bursts immediately so only freshest GPS frame is computed
            while True:
                try:
                    newer = self.loc_queue.get_nowait()
                    if newer is None:
                        item = None
                        break
                    item = newer
                except queue.Empty:
                    break
            if item is None or self.stop_event.is_set():
                break

            seq, loc_payload = item
            now_ts = time.time()
            now_mono = time.monotonic()
            lat = float(loc_payload["lat"])
            lng = float(loc_payload["lng"])

            with self.registry_lock:
                if not self.trail or haversine_meters(self.trail[-1]["lat"], self.trail[-1]["lng"], lat, lng) >= 2.0:
                    self.trail.append({"lat": round(lat, 6), "lng": round(lng, 6)})
                cur = self.peers_ref.get(self.device_id, {})
                cur.update(
                    {
                        "device_id": self.device_id,
                        "lat": round(lat, 6),
                        "lng": round(lng, 6),
                        "accuracy_m": loc_payload.get("accuracy_m"),
                        "speed_kmh": round(float(loc_payload.get("speed_kmh", 0.0)), 1),
                        "heading_deg": round(float(loc_payload.get("heading_deg", 0.0)), 1),
                        "trail": list(self.trail),
                        "updated_ts": now_ts,
                        "location_thread": threading.current_thread().name,
                        "location_thread_ident": threading.get_ident(),
                    }
                )
                self.peers_ref[self.device_id] = cur

                stale_ids = [
                    k for k, v in self.peers_ref.items()
                    if now_ts - float(v.get("updated_ts", 0.0)) > BEACON_TTL_SECONDS
                ]
                for sid in stale_ids:
                    if sid != self.device_id:
                        self.peers_ref.pop(sid, None)

                others = [
                    dict(v) for k, v in self.peers_ref.items()
                    if k != self.device_id and "lat" in v and "lng" in v
                ]
                self_snapshot = dict(cur)

            # Infer own heading from recent trail if caller omitted heading_deg while moving
            self_speed = float(self_snapshot.get("speed_kmh", 0.0))
            self_heading = float(self_snapshot.get("heading_deg", 0.0))
            if self_heading == 0.0 and len(self.trail) >= 2:
                prev_pt = self.trail[-2]
                if haversine_meters(prev_pt["lat"], prev_pt["lng"], lat, lng) >= 2.0:
                    self_heading = round(_bearing_deg(prev_pt["lat"], prev_pt["lng"], lat, lng), 1)
                    self_snapshot["heading_deg"] = self_heading

            nearest_m: float | None = None
            best_threat: dict[str, Any] | None = None
            best_threat_rank = (0, 0.0, float("inf"))  # (should_beep, severity, t_cpa)
            best_threat_peer_dist: float | None = None
            active_peer_ids = set()

            _severity_map = {
                "CROSS_CRITICAL": 3,
                "CROSS_WARNING": 2,
                "BLIND_SPOT_CAUTION": 1,
                "CLEAR": 0,
            }

            for o in others:
                pid = str(o.get("device_id") or "")
                active_peer_ids.add(pid)
                o_lat = float(o["lat"])
                o_lng = float(o["lng"])
                o_speed = float(o.get("speed_kmh", 0.0))
                o_heading = float(o.get("heading_deg", 0.0))
                o_trail = o.get("trail") or []
                if o_heading == 0.0 and len(o_trail) >= 2:
                    op = o_trail[-2]
                    if haversine_meters(float(op["lat"]), float(op["lng"]), o_lat, o_lng) >= 2.0:
                        o_heading = round(_bearing_deg(float(op["lat"]), float(op["lng"]), o_lat, o_lng), 1)

                dist_m = round(haversine_meters(lat, lng, o_lat, o_lng), 1)
                o["distance_m"] = dist_m

                closing_mps = 0.0
                prev = self.prev_peer_dist.get(pid)
                if prev is not None:
                    prev_dist, prev_t = prev
                    dt = now_mono - prev_t
                    if dt >= 0.2:
                        closing_mps = round((prev_dist - dist_m) / dt, 2)
                self.prev_peer_dist[pid] = (dist_m, now_mono)

                is_close = dist_m <= PROXIMITY_ZONE_M
                o["is_close"] = is_close
                peer_lbl = str(o.get("label") or "Nearby Vehicle") if is_close else "Vehicle"

                threat = evaluate_peer_threat(
                    self_lat=lat,
                    self_lng=lng,
                    self_speed_kmh=self_speed,
                    self_heading_deg=self_heading,
                    peer_lat=o_lat,
                    peer_lng=o_lng,
                    peer_speed_kmh=o_speed,
                    peer_heading_deg=o_heading,
                    peer_label=peer_lbl,
                    fallback_closing_mps=closing_mps,
                )
                o["threat"] = threat
                o["side"] = threat["side"]
                o["side_short"] = threat["side_short"]
                o["should_beep"] = threat["should_beep"]
                o["is_cross_traffic"] = threat["is_cross_traffic"]
                o["threat_reason"] = threat["threat_reason"]
                o["ui_status"] = threat["ui_status"]
                o["t_cpa_s"] = threat["t_cpa_s"]
                o["d_cpa_m"] = threat["d_cpa_m"]
                o["heading_diff_deg"] = threat["heading_diff_deg"]
                o["approaching"] = threat["approaching"]
                o["closing_speed_mps"] = threat["closing_speed_mps"]

                if not is_close:
                    o["label"] = ""
                    o["user_uid"] = ""
                    o["trail"] = []

                if nearest_m is None or dist_m < nearest_m:
                    nearest_m = dist_m

                sev = _severity_map.get(threat["alert_level"], 0)
                t_key = float(threat["t_cpa_s"]) if threat["t_cpa_s"] is not None else 999.0
                rank = (1 if threat["should_beep"] else 0, sev, -t_key)
                if best_threat is None or rank > best_threat_rank:
                    best_threat_rank = rank
                    best_threat = threat
                    best_threat_peer_dist = dist_m

            # Prune old peer distance history
            for old_pid in list(self.prev_peer_dist):
                if old_pid not in active_peer_ids:
                    self.prev_peer_dist.pop(old_pid, None)

            others.sort(key=lambda x: (0 if x.get("should_beep") else 1, x["distance_m"]))
            close_peers = [o for o in others if o["is_close"]]
            far_count = len(others) - len(close_peers)
            threat_peers = [o for o in close_peers if o.get("should_beep")]

            if best_threat is not None and best_threat.get("should_beep"):
                alert_info = {
                    "should_beep": True,
                    "proximity_alert": True,
                    "collision_alert": bool(best_threat["collision_alert"]),
                    "caution_alert": bool(best_threat["caution_alert"]),
                    "crash_imminent": bool(best_threat["crash_imminent"]),
                    "approaching": bool(best_threat["approaching"]),
                    "alert_level": best_threat["alert_level"],
                    "threat_reason": best_threat["threat_reason"],
                    "side": best_threat["side"],
                    "side_short": best_threat["side_short"],
                    "is_cross_traffic": bool(best_threat["is_cross_traffic"]),
                    "t_cpa_s": best_threat["t_cpa_s"],
                    "d_cpa_m": best_threat["d_cpa_m"],
                    "heading_diff_deg": best_threat["heading_diff_deg"],
                    "lateral_m": best_threat["lateral_m"],
                    "beep_interval_ms": int(best_threat["beep_interval_ms"]),
                    "beep_count": int(best_threat["beep_count"]),
                    "alert_message": best_threat["alert_message"],
                    "threat_distance_m": best_threat_peer_dist,
                }
            else:
                # SILENT! No crossing / blind-spot / same-lane collision threat!
                calm_reason = best_threat["threat_reason"] if best_threat else "NO_PEERS"
                calm_status = best_threat["ui_status"] if best_threat else "Road clear — Silent"
                alert_info = {
                    "should_beep": False,
                    "proximity_alert": False,
                    "collision_alert": False,
                    "caution_alert": False,
                    "crash_imminent": False,
                    "approaching": False,
                    "alert_level": "CLEAR",
                    "threat_reason": calm_reason,
                    "side": best_threat["side"] if best_threat else "CLEAR",
                    "side_short": "",
                    "is_cross_traffic": False,
                    "t_cpa_s": None,
                    "d_cpa_m": None,
                    "heading_diff_deg": best_threat["heading_diff_deg"] if best_threat else 0.0,
                    "lateral_m": None,
                    "beep_interval_ms": 0,
                    "beep_count": 0,
                    "alert_message": "",
                    "ui_status": calm_status,
                    "threat_distance_m": None,
                }

            result = {
                "self": self_snapshot,
                "others": others,
                "close_peers": close_peers,
                "threat_peers": threat_peers,
                "far_count": far_count,
                "active_count": 1 + len(others),
                "nearest_distance_m": nearest_m,
                "flood_throttled": False,
                **alert_info,
                "thresholds_m": {
                    "zone_1km": PROXIMITY_ZONE_M,
                    "cross_alert_max": CROSS_ALERT_MAX_DIST_M,
                    "same_lane_cpa": SAME_LANE_CPA_M,
                    "cross_cpa_critical": CROSS_CPA_CRITICAL_M,
                    "cross_cpa_warning": CROSS_CPA_WARNING_M,
                    "cross_cpa_caution": CROSS_CPA_CAUTION_M,
                },
                "threads": {
                    "device_thread": self.device_thread.name if self.device_thread else "",
                    "device_thread_ident": self.device_thread.ident if self.device_thread else None,
                    "location_thread": threading.current_thread().name,
                    "location_thread_ident": threading.get_ident(),
                },
                "_seq": seq,
            }
            with self._state_cond:
                self.latest_snapshot = self_snapshot
                self.latest_eval = result
                self._state_cond.notify_all()

    def _put_coalesced(self, q: queue.Queue, item: Any) -> None:
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    def submit_and_wait(
        self,
        dev_meta: dict[str, Any],
        loc_payload: dict[str, Any],
        timeout: float = 1.5,
    ) -> dict[str, Any]:
        """Accept live update cleanly with flood guard: excessive bursts return fresh cached state immediately."""
        now_mono = time.monotonic()
        with self._state_cond:
            while self.burst_times and (now_mono - self.burst_times[0]) > BURST_WINDOW_S:
                self.burst_times.popleft()
            gap = now_mono - self.last_ingest_mono
            if (
                self.latest_eval
                and (gap < MIN_BEACON_INTERVAL_S or len(self.burst_times) >= MAX_BURST_PER_WINDOW)
            ):
                cached = dict(self.latest_eval)
                cached.pop("_seq", None)
                cached["flood_throttled"] = True
                self.last_seen_ts = time.time()
                return cached
            self.last_ingest_mono = now_mono
            self.burst_times.append(now_mono)

        seq = time.monotonic_ns()
        self._put_coalesced(self.device_queue, (seq, dev_meta))
        self._put_coalesced(self.loc_queue, (seq, loc_payload))

        deadline = time.monotonic() + timeout
        with self._state_cond:
            while self.latest_eval.get("_seq", 0) < seq:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._state_cond.wait(timeout=remaining)
            res = dict(self.latest_eval)
        res.pop("_seq", None)
        return res


class DualThreadProximityEngine:
    """Thread-safe manager supporting >5 concurrent devices fairly via per-device thread pairs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._peers: dict[str, dict[str, Any]] = {}
        self._workers: dict[str, _DeviceWorkerPair] = {}

    def _get_or_create_worker(self, device_id: str) -> _DeviceWorkerPair:
        with self._lock:
            now_ts = time.time()
            stale_workers = [
                k for k, w in self._workers.items()
                if now_ts - w.last_seen_ts > BEACON_TTL_SECONDS and k != device_id
            ]
            for sid in stale_workers:
                old_w = self._workers.pop(sid, None)
                self._peers.pop(sid, None)
                if old_w:
                    old_w.stop()

            worker = self._workers.get(device_id)
            if worker is None or worker.stop_event.is_set():
                # Bound total live worker threads cleanly while allowing >5 (up to 128) simultaneous devices
                if len(self._workers) >= MAX_ACTIVE_DEVICES:
                    oldest_id = min(self._workers, key=lambda k: self._workers[k].last_seen_ts)
                    oldest_w = self._workers.pop(oldest_id, None)
                    self._peers.pop(oldest_id, None)
                    if oldest_w:
                        oldest_w.stop()

                worker = _DeviceWorkerPair(
                    device_id=device_id,
                    registry_lock=self._lock,
                    peers_ref=self._peers,
                )
                worker.start()
                self._workers[device_id] = worker
            return worker

    def update_beacon(
        self,
        *,
        device_id: str,
        label: str,
        lat: float,
        lng: float,
        speed_kmh: float = 0.0,
        heading_deg: float = 0.0,
        accuracy_m: float | None = None,
        user_uid: str = "",
    ) -> dict[str, Any]:
        worker = self._get_or_create_worker(device_id)
        dev_meta = {
            "device_id": device_id,
            "label": label.strip()[:40] or "Road User",
            "user_uid": user_uid.strip()[:32],
        }
        loc_payload = {
            "lat": lat,
            "lng": lng,
            "accuracy_m": accuracy_m,
            "speed_kmh": speed_kmh,
            "heading_deg": heading_deg,
        }
        return worker.submit_and_wait(dev_meta, loc_payload)

    def remove_beacon(self, device_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(device_id, None)
            self._peers.pop(device_id, None)
        if worker:
            worker.stop()


proximity_engine = DualThreadProximityEngine()
