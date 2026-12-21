"""Location fusion (Tier A-D), point-in-polygon zone checks, and AP reverse geocoding."""

from __future__ import annotations

from functools import lru_cache
import math
import os
import threading
import time
from typing import Any

import httpx

from .database import load_config_json

_PETRO_CACHE: dict[tuple[float, float, int], tuple[float, dict[str, Any]]] = {}
_PETRO_CACHE_LOCK = threading.Lock()
_PETRO_CACHE_TTL_SEC = 300.0


def haversine_meters(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _point_in_ring(lat: float, lng: float, ring: list[list[float]], geojson_order: bool) -> bool:
    """Ray-casting point-in-polygon check."""
    inside = False
    n = len(ring)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        if geojson_order:
            xi, yi = ring[i][1], ring[i][0]
            xj, yj = ring[j][1], ring[j][0]
        else:
            xi, yi = ring[i][0], ring[i][1]
            xj, yj = ring[j][0], ring[j][1]
        intersect = ((yi > lng) != (yj > lng)) and (
            lat < (xj - xi) * (lng - yi) / ((yj - yi) or 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def lookup_district_offline(lat: float, lng: float) -> tuple[str, str]:
    """Resolve Andhra Pradesh district and fallback description from config/districts.json."""
    cfg = load_config_json("districts.json")
    districts = cfg.get("districts", [])

    for d in districts:
        poly = d.get("polygon", [])
        if poly and _point_in_ring(lat, lng, poly, geojson_order=False):
            return d["name"], f"{d['name']} District, Andhra Pradesh ({lat:.5f}, {lng:.5f})"

    # Nearest district center fallback within Andhra Pradesh
    best_name = "Kurnool"
    best_dist = float("inf")
    for d in districts:
        center = d.get("center")
        if center:
            dist = haversine_meters(lat, lng, center[0], center[1])
            if dist < best_dist:
                best_dist = dist
                best_name = d["name"]
    return best_name, f"Near {best_name}, Andhra Pradesh ({lat:.5f}, {lng:.5f})"


def check_restricted_zone(lat: float, lng: float) -> dict[str, Any] | None:
    """Check if coordinates fall inside a configured GeoJSON zone in config/zones.json."""
    try:
        zones = load_config_json("zones.json")
    except FileNotFoundError:
        return None

    for feature in zones.get("features", []):
        geom = feature.get("geometry", {})
        if geom.get("type") == "Polygon":
            coords = geom.get("coordinates", [])
            if coords and _point_in_ring(lat, lng, coords[0], geojson_order=True):
                props = feature.get("properties", {})
                return {
                    "zone_id": props.get("zone_id", ""),
                    "name": props.get("name", "Restricted Zone"),
                    "zone_type": props.get("zone_type", "no_parking"),
                    "district": props.get("district", ""),
                    "applicable_violations": props.get("applicable_violations", []),
                }
    return None


@lru_cache(maxsize=512)
def _nominatim_lookup(lat_r: float, lng_r: float) -> dict[str, Any] | None:
    """Cached Nominatim reverse geocode rounded to ~11m precision."""
    try:
        with httpx.Client(timeout=2.0) as client:
            resp = client.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"format": "jsonv2", "lat": lat_r, "lon": lng_r, "zoom": 17},
                headers={"User-Agent": "ChallanKarta-AP-Traffic/1.0"},
            )
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


def reverse_geocode(lat: float, lng: float) -> dict[str, Any]:
    """Reverse geocode via Nominatim with accurate AP district polygon + city matching."""
    offline_district, offline_addr = lookup_district_offline(lat, lng)
    address = offline_addr
    district = offline_district
    geocoder_source = "offline_polygon"

    data = _nominatim_lookup(round(lat, 4), round(lng, 4))
    if data:
        display = data.get("display_name")
        if display:
            address = display
            geocoder_source = "nominatim"
        addr_obj = data.get("address", {})
        # Prefer granular locality fields (town/city/village) before broad regional fallbacks
        candidates = [
            addr_obj.get("city"),
            addr_obj.get("town"),
            addr_obj.get("village"),
            addr_obj.get("suburb"),
            addr_obj.get("county"),
            addr_obj.get("state_district"),
            display,
        ]
        cfg = load_config_json("districts.json")
        districts = cfg.get("districts", [])
        matched = False
        for cand in candidates:
            if not cand:
                continue
            cand_l = str(cand).lower()
            for d in districts:
                names = [d["name"].lower()] + [c.lower() for c in d.get("cities", [])]
                if any(n in cand_l for n in names):
                    district = d["name"]
                    matched = True
                    break
            if matched:
                break

    zone = check_restricted_zone(lat, lng)
    return {
        "address": address,
        "district": district,
        "geocoder_source": geocoder_source,
        "zone": zone,
    }


def fuse_location(
    *,
    device_lat: float | None,
    device_lng: float | None,
    device_accuracy_m: float | None,
    exif_lat: float | None,
    exif_lng: float | None,
    fallback_lat: float | None = None,
    fallback_lng: float | None = None,
    fallback_source: str = "last_known",
) -> dict[str, Any]:
    """Fuse EXIF GPS, device GPS, and past/fallback coordinates so live demos never get stuck."""
    has_device = device_lat is not None and device_lng is not None
    has_exif = exif_lat is not None and exif_lng is not None

    if has_device and has_exif:
        diff_m = haversine_meters(exif_lat, exif_lng, device_lat, device_lng)  # type: ignore[arg-type]
        if diff_m <= 50.0:
            geo = reverse_geocode(device_lat, device_lng)  # type: ignore[arg-type]
            return {
                "lat": round(float(device_lat), 6),  # type: ignore[arg-type]
                "lng": round(float(device_lng), 6),  # type: ignore[arg-type]
                "accuracy_m": round(float(device_accuracy_m or 12.0), 1),
                "source": "exif+device",
                "tier": "A",
                "location_confidence": "high",
                "needs_pin_confirm": False,
                "blocked": False,
                "exif_device_distance_m": round(diff_m, 1),
                **geo,
            }
        # EXIF and device disagree (>50m): use device GPS, require pin confirmation, flag distance
        geo = reverse_geocode(device_lat, device_lng)  # type: ignore[arg-type]
        return {
            "lat": round(float(device_lat), 6),  # type: ignore[arg-type]
            "lng": round(float(device_lng), 6),  # type: ignore[arg-type]
            "accuracy_m": round(float(device_accuracy_m or 25.0), 1),
            "source": "device",
            "tier": "B",
            "location_confidence": "medium",
            "needs_pin_confirm": True,
            "blocked": False,
            "exif_device_distance_m": round(diff_m, 1),
            **geo,
        }

    if has_device:
        geo = reverse_geocode(device_lat, device_lng)  # type: ignore[arg-type]
        return {
            "lat": round(float(device_lat), 6),  # type: ignore[arg-type]
            "lng": round(float(device_lng), 6),  # type: ignore[arg-type]
            "accuracy_m": round(float(device_accuracy_m or 20.0), 1),
            "source": "device",
            "tier": "B",
            "location_confidence": "medium",
            "needs_pin_confirm": True,
            "blocked": False,
            "exif_device_distance_m": None,
            **geo,
        }

    if has_exif:
        geo = reverse_geocode(exif_lat, exif_lng)  # type: ignore[arg-type]
        return {
            "lat": round(float(exif_lat), 6),  # type: ignore[arg-type]
            "lng": round(float(exif_lng), 6),  # type: ignore[arg-type]
            "accuracy_m": 25.0,
            "source": "exif",
            "tier": "C",
            "location_confidence": "medium",
            "needs_pin_confirm": True,
            "blocked": False,
            "exif_device_distance_m": None,
            **geo,
        }

    if fallback_lat is not None and fallback_lng is not None:
        geo = reverse_geocode(fallback_lat, fallback_lng)
        return {
            "lat": round(float(fallback_lat), 6),
            "lng": round(float(fallback_lng), 6),
            "accuracy_m": 150.0,
            "source": fallback_source,
            "tier": "C",
            "location_confidence": "medium",
            "needs_pin_confirm": True,
            "blocked": False,
            "exif_device_distance_m": None,
            **geo,
        }

    # Never fail with Location Required during live demos/submissions — fall back to default AP coords
    if os.getenv("CHALLANKARTA_ALLOW_FALLBACK_LOCATION", "1") == "1":
        def_lat, def_lng = 16.5787, 82.0061
        geo = reverse_geocode(def_lat, def_lng)
        return {
            "lat": def_lat,
            "lng": def_lng,
            "accuracy_m": 250.0,
            "source": "default_fallback",
            "tier": "C",
            "location_confidence": "low",
            "needs_pin_confirm": True,
            "blocked": False,
            "exif_device_distance_m": None,
            **geo,
        }

    return {
        "lat": None,
        "lng": None,
        "accuracy_m": None,
        "source": "none",
        "tier": "D",
        "location_confidence": "low",
        "needs_pin_confirm": False,
        "blocked": True,
        "exif_device_distance_m": None,
        "address": "Location unavailable — GPS or photo EXIF location is mandatory evidence.",
        "district": "Unknown",
        "geocoder_source": "none",
        "zone": None,
    }


def find_nearest_police_station(lat: float, lng: float) -> dict[str, Any]:
    """Locate the closest Police/Traffic station & highway patrol unit for automatic SOS dispatch."""
    try:
        cfg = load_config_json("emergency_stations.json")
        stations = cfg.get("police_stations", [])
    except FileNotFoundError:
        stations = []

    if not stations:
        dist_name, addr = lookup_district_offline(lat, lng)
        return {
            "id": "PS-112",
            "name": f"{dist_name} Traffic Control & Emergency Desk",
            "district": dist_name,
            "phone": "100 / 112",
            "staff_contact": "112",
            "unit": "District Quick Response",
            "distance_km": 1.0,
            "address": addr,
        }

    best = None
    best_dist = float("inf")
    for s in stations:
        d_m = haversine_meters(lat, lng, float(s["lat"]), float(s["lng"]))
        if d_m < best_dist:
            best_dist = d_m
            best = dict(s)
            best["distance_km"] = round(d_m / 1000.0, 2)
    return best  # type: ignore[return-value]


def find_nearby_petrol_and_tolls(lat: float, lng: float, radius_m: int = 8000) -> dict[str, Any]:
    """Query live OpenStreetMap Overpass for nearby petrol pumps & toll gates with 5-min spatial cache."""
    cache_key = (round(float(lat), 2), round(float(lng), 2), int(radius_m))
    now = time.monotonic()
    with _PETRO_CACHE_LOCK:
        cached = _PETRO_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _PETRO_CACHE_TTL_SEC:
            out = dict(cached[1])
            out["cache_hit"] = True
            return out

    live_items: list[dict[str, Any]] = []
    source = "offline_directory"

    query = (
        f"[out:json][timeout:2];("
        f"node[\"amenity\"=\"fuel\"](around:{radius_m},{lat},{lng});"
        f"way[\"amenity\"=\"fuel\"](around:{radius_m},{lat},{lng});"
        f"node[\"barrier\"=\"toll_booth\"](around:{max(radius_m, 25000)},{lat},{lng});"
        f");out center 15;"
    )
    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.post("https://overpass-api.de/api/interpreter", data={"data": query})
            if resp.status_code == 200:
                elements = resp.json().get("elements", [])
                for el in elements:
                    tags = el.get("tags", {})
                    elat = el.get("lat") or (el.get("center") or {}).get("lat")
                    elng = el.get("lon") or (el.get("center") or {}).get("lon")
                    if elat is None or elng is None:
                        continue
                    is_toll = tags.get("barrier") == "toll_booth" or "toll" in str(tags.get("name", "")).lower()
                    kind = "toll_gate" if is_toll else "petrol_pump"
                    name = tags.get("name") or tags.get("brand") or ("Highway Toll Plaza" if is_toll else "Petrol Pump / Fuel Station")
                    phone = tags.get("phone") or tags.get("contact:phone") or ("1033" if is_toll else "1800-2333-555")
                    dist_km = round(haversine_meters(lat, lng, float(elat), float(elng)) / 1000.0, 2)
                    live_items.append({
                        "name": name,
                        "kind": kind,
                        "brand": tags.get("brand") or tags.get("operator") or ("NHAI Toll Plaza" if is_toll else "Fuel Station"),
                        "lat": round(float(elat), 6),
                        "lng": round(float(elng), 6),
                        "distance_km": dist_km,
                        "phone": phone,
                        "highlighted": is_toll,
                        "services": (
                            "24x7 NHAI Toll Plaza — Emergency Fuel Assistance, Patrol, Crane & Ambulance (Call 1033)"
                            if is_toll
                            else "Petrol / Diesel / Air & Emergency Fuel Aid"
                        ),
                    })
                if live_items:
                    source = "openstreetmap_overpass"
    except Exception:
        pass

    # Merge with curated local highway petrol pumps & toll gates if Overpass returned empty or sparse
    try:
        cfg = load_config_json("emergency_stations.json")
        for row in cfg.get("petrol_and_tolls", []):
            dist_km = round(haversine_meters(lat, lng, float(row["lat"]), float(row["lng"])) / 1000.0, 2)
            item = dict(row)
            item["distance_km"] = dist_km
            item["highlighted"] = item.get("kind") == "toll_gate"
            live_items.append(item)
    except FileNotFoundError:
        pass

    # Deduplicate by name prefix + sort nearest first
    seen: set[str] = set()
    sorted_items: list[dict[str, Any]] = []
    for it in sorted(live_items, key=lambda x: float(x.get("distance_km", 9999))):
        key = f"{it['kind']}:{str(it['name']).lower()[:22]}"
        if key in seen:
            continue
        seen.add(key)
        sorted_items.append(it)

    pumps = [x for x in sorted_items if x["kind"] == "petrol_pump"][:8]
    tolls = [x for x in sorted_items if x["kind"] == "toll_gate"][:5]
    nearest_pump = pumps[0] if pumps else None
    nearest_toll = tolls[0] if tolls else None

    toll_aid_note = (
        "Highlight: Check emergency fuel & roadside assistance at the nearest Highway Toll Plaza via NHAI 1033 "
        "(availability of free/emergency top-up fuel, towing, patrol & ambulance varies by plaza/concessionaire)."
    )
    if nearest_toll and nearest_pump:
        help_answer = (
            f"★ Nearest Toll Plaza Help: {nearest_toll['name']} ({nearest_toll['distance_km']} km — call {nearest_toll['phone']} for emergency fuel/roadside aid). "
            f"Nearest Petrol Pump: {nearest_pump['name']} ({nearest_pump['distance_km']} km — call {nearest_pump['phone']})."
        )
    elif nearest_toll:
        help_answer = (
            f"★ Nearest Toll Plaza Help: {nearest_toll['name']} ({nearest_toll['distance_km']} km). "
            f"Call NHAI Toll Emergency {nearest_toll['phone']} for emergency fuel delivery, patrol, or towing."
        )
    elif nearest_pump:
        help_answer = (
            f"Nearest petrol pump is {nearest_pump['name']} ({nearest_pump['distance_km']} km away). "
            f"Call {nearest_pump['phone']} or NHAI Toll Helpline 1033 for emergency highway fuel aid."
        )
    else:
        help_answer = "Call National Highway Toll Helpline 1033 or Fuel Roadside Support 1800-2333-555 with your GPS pin."

    result = {
        "source": source,
        "cache_hit": False,
        "petrol_pumps": pumps,
        "toll_gates": tolls,
        "nearest_pump": nearest_pump,
        "nearest_toll": nearest_toll,
        "toll_aid_note": toll_aid_note,
        "help_answer": help_answer,
        "helplines": [
            {"label": "NHAI Toll Plaza Fuel & Emergency Aid", "phone": "1033", "highlight": True},
            {"label": "Police / Ambulance / Fire SOS", "phone": "112", "highlight": True},
            {"label": "IndianOil / HPCL Road Help", "phone": "1800-2333-555", "highlight": False},
        ],
    }
    with _PETRO_CACHE_LOCK:
        if len(_PETRO_CACHE) > 200:
            _PETRO_CACHE.clear()
        _PETRO_CACHE[cache_key] = (now, result)
    return result
