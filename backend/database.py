"""SQLite database connection, schema initialization, migrations, and index management."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

_INIT_DB_LOCK = threading.Lock()

APP_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("CHALLANKARTA_DATA_DIR", str(APP_DIR / "data")))
UPLOADS_DIR = Path(os.getenv("CHALLANKARTA_UPLOADS_DIR", str(APP_DIR / "uploads")))
CONFIG_DIR = Path(os.getenv("CHALLANKARTA_CONFIG_DIR", str(APP_DIR / "config")))
WEIGHTS_DIR = Path(os.getenv("CHALLANKARTA_WEIGHTS_DIR", str(APP_DIR / "weights")))
DB_PATH = Path(os.getenv("CHALLANKARTA_DB_PATH", str(DATA_DIR / "challankarta.db")))


def ensure_directories() -> None:
    """Ensure runtime directories for database, uploads, and weights exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "media").mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "annotated").mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "audio").mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "defence").mkdir(parents=True, exist_ok=True)
    (UPLOADS_DIR / "sos").mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    """Return a configured SQLite connection with row factory and WAL mode."""
    ensure_directories()
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    """Context manager that commits on success and rolls back on exception."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = [r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    if column not in cols:
        try:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise


def init_db() -> None:
    """Create tables, apply safe schema migrations, and build indexes."""
    with _INIT_DB_LOCK, db_session() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                name TEXT NOT NULL,
                badge_id TEXT NOT NULL,
                district TEXT NOT NULL,
                email TEXT NOT NULL,
                phone TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('OFFICER', 'SUPERVISOR')),
                hide_name_in_challan INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS citizens (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                name TEXT NOT NULL,
                phone TEXT NOT NULL DEFAULT '',
                district TEXT NOT NULL DEFAULT 'Kurnool',
                lat REAL,
                lng REAL,
                last_address TEXT NOT NULL DEFAULT '',
                points INTEGER NOT NULL DEFAULT 0,
                accepted_reports INTEGER NOT NULL DEFAULT 0,
                total_reports INTEGER NOT NULL DEFAULT 0,
                rejected_reports INTEGER NOT NULL DEFAULT 0,
                reputation_score INTEGER NOT NULL DEFAULT 100,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS vip_registry (
                plate TEXT PRIMARY KEY,
                sticker_type TEXT NOT NULL,
                designation TEXT NOT NULL DEFAULT '',
                constituency TEXT NOT NULL DEFAULT '',
                vehicle_class TEXT NOT NULL DEFAULT 'Car / SUV',
                valid_until TEXT NOT NULL DEFAULT '2029-12-31',
                active INTEGER NOT NULL DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS reporters (
                fp TEXT PRIMARY KEY,
                score INTEGER NOT NULL DEFAULT 100,
                total_reports INTEGER NOT NULL DEFAULT 0,
                rejected_reports INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily_rate_limits (
                fp TEXT NOT NULL,
                day TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (fp, day)
            );

            CREATE TABLE IF NOT EXISTS ai_cache (
                sha256 TEXT PRIMARY KEY,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reports (
                id TEXT PRIMARY KEY,
                plate TEXT NOT NULL DEFAULT 'UNKNOWN',
                violation TEXT NOT NULL DEFAULT 'Processing...',
                violation_id TEXT NOT NULL DEFAULT 'unclassified_review',
                subtype TEXT NOT NULL DEFAULT '',
                fine_section TEXT NOT NULL DEFAULT '',
                fine_amount_inr INTEGER NOT NULL DEFAULT 0,
                confidence REAL NOT NULL DEFAULT 0.0,
                authenticity INTEGER NOT NULL DEFAULT 50,
                authenticity_flags_json TEXT NOT NULL DEFAULT '[]',
                lat REAL,
                lng REAL,
                accuracy_m REAL,
                location_source TEXT NOT NULL DEFAULT 'device',
                location_tier TEXT NOT NULL DEFAULT 'D',
                location_confidence TEXT NOT NULL DEFAULT 'low',
                address TEXT NOT NULL DEFAULT '',
                district TEXT NOT NULL DEFAULT 'Unknown',
                media_path TEXT NOT NULL,
                annotated_path TEXT NOT NULL DEFAULT '',
                extra_media_json TEXT NOT NULL DEFAULT '[]',
                audio_path TEXT NOT NULL DEFAULT '',
                media_type TEXT NOT NULL DEFAULT 'image',
                media_sha256 TEXT NOT NULL DEFAULT '',
                vehicle_type TEXT NOT NULL DEFAULT 'Unknown',
                vehicle_color TEXT NOT NULL DEFAULT 'Unknown',
                vehicle_make TEXT NOT NULL DEFAULT 'Unknown',
                person_count INTEGER NOT NULL DEFAULT 0,
                helmet_status TEXT NOT NULL DEFAULT 'Unknown',
                incident_datetime TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                detections_json TEXT NOT NULL DEFAULT '[]',
                citizen_claimed TEXT NOT NULL DEFAULT '',
                inference_mode TEXT NOT NULL DEFAULT 'LOCAL',
                demo_banner TEXT NOT NULL DEFAULT '',
                analysis_step TEXT NOT NULL DEFAULT 'uploading',
                analysis_error TEXT NOT NULL DEFAULT '',
                zone_match TEXT NOT NULL DEFAULT '',
                confirmed INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'PROCESSING',
                reject_reason TEXT NOT NULL DEFAULT '',
                reporter_fp TEXT NOT NULL DEFAULT '',
                citizen_username TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS challans (
                id TEXT PRIMARY KEY,
                report_id TEXT NOT NULL,
                plate TEXT NOT NULL,
                officer_id INTEGER NOT NULL,
                officer_name TEXT NOT NULL DEFAULT '',
                officer_badge TEXT NOT NULL DEFAULT '',
                hide_officer_name INTEGER NOT NULL DEFAULT 0,
                device_fp TEXT NOT NULL DEFAULT '',
                district TEXT NOT NULL,
                violation TEXT NOT NULL,
                fine_section TEXT NOT NULL DEFAULT '',
                fine_amount_inr INTEGER NOT NULL DEFAULT 0,
                text_en TEXT NOT NULL,
                text_te TEXT NOT NULL,
                text_hi TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'ISSUED',
                issued_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (report_id) REFERENCES reports(id),
                FOREIGN KEY (officer_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS defence_cases (
                id TEXT PRIMARY KEY,
                challan_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                evidence_path TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'OPEN',
                officer_notes TEXT NOT NULL DEFAULT '',
                reviewed_by INTEGER,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (challan_id) REFERENCES challans(id)
            );

            CREATE TABLE IF NOT EXISTS sos_alerts (
                id TEXT PRIMARY KEY,
                reporter_uid TEXT NOT NULL DEFAULT '',
                reporter_name TEXT NOT NULL DEFAULT '',
                reporter_phone TEXT NOT NULL DEFAULT '',
                sos_type TEXT NOT NULL DEFAULT 'Accident',
                description TEXT NOT NULL DEFAULT '',
                lat REAL,
                lng REAL,
                district TEXT NOT NULL DEFAULT 'Unknown',
                address TEXT NOT NULL DEFAULT '',
                media_path TEXT NOT NULL DEFAULT '',
                media_type TEXT NOT NULL DEFAULT 'image',
                dispatched_station TEXT NOT NULL DEFAULT '',
                dispatched_contact TEXT NOT NULL DEFAULT '100 / 112',
                dispatched_unit TEXT NOT NULL DEFAULT '',
                distance_km REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'DISPATCHED',
                acknowledged_by TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_id INTEGER,
                actor_name TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                device_fp TEXT NOT NULL DEFAULT '',
                action TEXT NOT NULL,
                target_type TEXT NOT NULL,
                target_id TEXT NOT NULL,
                details_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_reports_plate ON reports(plate);
            CREATE INDEX IF NOT EXISTS idx_reports_district ON reports(district);
            CREATE INDEX IF NOT EXISTS idx_reports_status ON reports(status);
            CREATE INDEX IF NOT EXISTS idx_reports_created_at ON reports(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_reports_confirmed_status ON reports(confirmed, status);

            CREATE INDEX IF NOT EXISTS idx_challans_plate ON challans(plate);
            CREATE INDEX IF NOT EXISTS idx_challans_status ON challans(status);
            CREATE INDEX IF NOT EXISTS idx_challans_district ON challans(district);

            CREATE INDEX IF NOT EXISTS idx_defence_challan_id ON defence_cases(challan_id);
            CREATE INDEX IF NOT EXISTS idx_audit_target ON audit_log(target_type, target_id);
            """
        )
        _ensure_column(conn, "users", "hide_name_in_challan", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "users", "user_uid", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "citizens", "user_uid", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "reports", "citizen_username", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "reports", "reporter_uid", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "reports", "sticker_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "reports", "plate_deblur_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "reports", "vehicle_info_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "reports", "ela_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "reports", "audio_analysis_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "reports", "ai_score", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "reports", "ai_detection_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "reports", "is_ai_blocked", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "reports", "image_dhash", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "reports", "complaints_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "reports", "batch_id", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "reports", "is_evidence_valid", "INTEGER NOT NULL DEFAULT 1")
        _ensure_column(conn, "reports", "invalid_reason", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "reports", "evidence_decision_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "reports", "incident_analysis_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "reports", "auto_sos_id", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "sos_alerts", "ai_analysis_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "sos_alerts", "notification_status_json", "TEXT NOT NULL DEFAULT '{}'")
        _ensure_column(conn, "sos_alerts", "linked_report_id", "TEXT NOT NULL DEFAULT ''")
        _ensure_column(conn, "sos_alerts", "detected_violations_json", "TEXT NOT NULL DEFAULT '[]'")
        _ensure_column(conn, "challans", "hide_officer_name", "INTEGER NOT NULL DEFAULT 0")
        _ensure_column(conn, "challans", "text_hi", "TEXT NOT NULL DEFAULT ''")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reports_citizen ON reports(citizen_username)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reports_uid ON reports(reporter_uid)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reports_batch ON reports(batch_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reports_dhash ON reports(image_dhash)")

        # Backfill unique User IDs on any existing users/citizens without one
        for tbl, prefix in (("users", "CK-OFF"), ("citizens", "CK-USR")):
            missing = conn.execute(f"SELECT id FROM {tbl} WHERE user_uid = '' OR user_uid IS NULL").fetchall()
            for row in missing:
                uid = f"{prefix}-{uuid.uuid4().hex[:8].upper()}"
                conn.execute(f"UPDATE {tbl} SET user_uid = ? WHERE id = ?", (uid, row["id"]))

        # Ensure VIP MLA/MP registry is seeded from config/vip_stickers.json if empty
        vip_cnt = conn.execute("SELECT COUNT(*) FROM vip_registry").fetchone()[0]
        if vip_cnt == 0:
            try:
                vip_cfg = load_config_json("vip_stickers.json")
                rows = [
                    (
                        v["plate"].strip().upper(),
                        v.get("sticker_type", "MLA").upper(),
                        v.get("designation", ""),
                        v.get("constituency", ""),
                        v.get("vehicle_class", "Car / SUV"),
                        v.get("valid_until", "2029-12-31"),
                        1 if v.get("active", True) else 0,
                    )
                    for v in vip_cfg.get("authorized_vehicles", [])
                    if v.get("plate")
                ]
                if rows:
                    conn.executemany(
                        """
                        INSERT OR IGNORE INTO vip_registry (
                            plate, sticker_type, designation, constituency, vehicle_class, valid_until, active
                        ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
            except FileNotFoundError:
                pass


def log_audit(
    conn: sqlite3.Connection,
    *,
    actor_id: int | None,
    actor_name: str,
    actor_role: str,
    device_fp: str,
    action: str,
    target_type: str,
    target_id: str,
    details: dict[str, Any] | None = None,
    created_at: str,
) -> None:
    """Insert an immutable audit record inside an open transaction."""
    conn.execute(
        """
        INSERT INTO audit_log
            (actor_id, actor_name, actor_role, device_fp, action, target_type, target_id, details_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            actor_id,
            actor_name,
            actor_role,
            device_fp,
            action,
            target_type,
            target_id,
            json.dumps(details or {}, ensure_ascii=False),
            created_at,
        ),
    )


def load_config_json(filename: str) -> dict[str, Any]:
    """Load JSON configuration from app/config/ (or fallback /config/)."""
    candidates = [CONFIG_DIR / filename, Path("/config") / filename]
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Config file {filename} not found in {candidates}")
