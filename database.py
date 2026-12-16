"""
database.py — Persistent SQLite storage (data/surveillance.db) + CSV/JSON backups.

Stores:
- cameras: Multi-camera configurations with name, source, location, and active state.
- persons: Rich person profiles (full_name, address, mobile_number, organization,
  category, linked_plate, notes) cross-linked with vehicles.
- watchlist: Stolen/suspect vehicles synced with data/watchlist.csv.
- detections: Complete detection & alert history with location and person details.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np
import pandas as pd

INDIAN_PLATE_REGEX = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class MatchResult:
    """Result of checking a detection against the watchlist and reference photos."""

    alert_status: str
    matched_plate: Optional[str] = None
    matched_file: Optional[str] = None
    matched_vehicle_id: Optional[int] = None
    matched_model: Optional[str] = None
    linked_person_id: Optional[int] = None
    similarity_score: float = 0.0
    details: str = ""


def validate_email(email: str) -> tuple[bool, str]:
    """Validate email address format."""
    e = email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", e):
        return False, "Please enter a valid Email ID (e.g., name@domain.com)."
    return True, e


def validate_mobile(mobile: str) -> tuple[bool, str]:
    """Validate optional 10-digit Indian mobile number."""
    cleaned = re.sub(r"[\s\-+]", "", mobile.strip())
    if not cleaned:
        return True, ""
    if cleaned.startswith("91") and len(cleaned) == 12:
        cleaned = cleaned[2:]
    if not re.fullmatch(r"[6-9][0-9]{9}", cleaned):
        return False, "Mobile number must be a valid 10-digit number (starting with 6-9)."
    return True, cleaned


def validate_camera_source(source: str) -> tuple[bool, str]:
    """Validate camera index (0, 1, ...) or HTTP/RTSP stream URL."""
    s = source.strip()
    if not s:
        return False, "Camera source cannot be empty."
    if s.isdigit():
        return True, s
    if s.startswith(("http://", "https://", "rtsp://")):
        return True, s
    return False, "Camera source must be a webcam index (e.g. 0) or start with http://, https://, or rtsp://."


def _normalize_vehicle_type(vtype: str) -> str:
    v = vtype.strip().lower()
    if v in ("motorcycle", "bike", "two-wheeler", "scooter"):
        return "bike"
    return v


def _compute_hsv_hist(image_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [24, 24], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


class WatchlistManager:
    """Manages persistent SQLite storage, CSV/JSON backups, and cross-referencing."""

    def __init__(self, data_dir: Union[str, Path] = "data") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.watchlist_path = self.data_dir / "watchlist.csv"
        self.persons_dir = self.data_dir / "persons"
        self.persons_dir.mkdir(parents=True, exist_ok=True)
        self.vehicles_dir = self.data_dir / "vehicles"
        self.vehicles_dir.mkdir(parents=True, exist_ok=True)
        self.stolen_vehicles_dir = self.data_dir / "stolen_vehicles"
        self.db_path = self.data_dir / "surveillance.db"

        self._init_db()
        self._seed_defaults()
        self.watchlist_df = self.get_watchlist_df()
        self._orb = cv2.ORB_create(nfeatures=256)
        self._bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._vehicle_refs = self._load_vehicle_refs()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cameras (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    location TEXT NOT NULL,
                    is_active INTEGER DEFAULT 1
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL UNIQUE,
                    address TEXT DEFAULT '',
                    mobile_number TEXT DEFAULT '',
                    organization TEXT DEFAULT '',
                    category TEXT DEFAULT 'Suspect',
                    linked_plate TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT NOT NULL UNIQUE,
                    vehicle_type TEXT DEFAULT '',
                    model TEXT DEFAULT '',
                    color TEXT DEFAULT '',
                    status TEXT DEFAULT 'STOLEN',
                    notes TEXT DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehicles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate_number TEXT DEFAULT '',
                    vehicle_type TEXT DEFAULT 'Car',
                    model_name TEXT DEFAULT '',
                    color TEXT DEFAULT '',
                    status TEXT DEFAULT 'Stolen',
                    linked_person_id INTEGER DEFAULT NULL,
                    notes TEXT DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    username TEXT NOT NULL UNIQUE,
                    mobile_number TEXT NOT NULL,
                    organization TEXT DEFAULT '',
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cctv_timeline_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    video_name TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    offset_seconds INTEGER NOT NULL,
                    hhmmss TEXT NOT NULL,
                    real_timestamp TEXT DEFAULT '',
                    camera_name TEXT DEFAULT '',
                    location TEXT DEFAULT '',
                    entity_label TEXT DEFAULT '',
                    activity TEXT DEFAULT '',
                    attributes TEXT DEFAULT '',
                    linked_vehicle TEXT DEFAULT '',
                    snapshot_path TEXT DEFAULT '',
                    created_by INTEGER DEFAULT NULL
                )
                """
            )
            for alter_sql in (
                "ALTER TABLE cameras ADD COLUMN latitude REAL DEFAULT 18.5204",
                "ALTER TABLE cameras ADD COLUMN longitude REAL DEFAULT 73.8567",
                "ALTER TABLE cameras ADD COLUMN created_by INTEGER DEFAULT NULL",
                "ALTER TABLE cameras ADD COLUMN op_start_hour INTEGER DEFAULT 0",
                "ALTER TABLE cameras ADD COLUMN op_end_hour INTEGER DEFAULT 24",
                "ALTER TABLE cameras ADD COLUMN zone_coords TEXT DEFAULT ''",
                "ALTER TABLE persons ADD COLUMN created_by INTEGER DEFAULT NULL",
                "ALTER TABLE watchlist ADD COLUMN created_by INTEGER DEFAULT NULL",
                "ALTER TABLE vehicles ADD COLUMN created_by INTEGER DEFAULT NULL",
                "ALTER TABLE detections ADD COLUMN latitude REAL DEFAULT 18.5204",
                "ALTER TABLE detections ADD COLUMN longitude REAL DEFAULT 73.8567",
                "ALTER TABLE detections ADD COLUMN match_status TEXT DEFAULT 'Unknown'",
                "ALTER TABLE detections ADD COLUMN occupation TEXT DEFAULT 'Unknown'",
                "ALTER TABLE detections ADD COLUMN organization TEXT DEFAULT ''",
                "ALTER TABLE detections ADD COLUMN person_id INTEGER DEFAULT NULL",
                "ALTER TABLE detections ADD COLUMN vehicle_id INTEGER DEFAULT NULL",
                "ALTER TABLE detections ADD COLUMN created_by INTEGER DEFAULT NULL",
                "ALTER TABLE detections ADD COLUMN face_crop_path TEXT DEFAULT ''",
                "ALTER TABLE detections ADD COLUMN observed_activity TEXT DEFAULT 'Normal Entry'",
                "ALTER TABLE detections ADD COLUMN upper_body_color TEXT DEFAULT ''",
                "ALTER TABLE detections ADD COLUMN arrival_mode TEXT DEFAULT 'On Foot'",
                "ALTER TABLE detections ADD COLUMN start_time TEXT DEFAULT ''",
                "ALTER TABLE detections ADD COLUMN end_time TEXT DEFAULT ''",
                "ALTER TABLE detections ADD COLUMN duration_sec REAL DEFAULT 0.0",
                "ALTER TABLE detections ADD COLUMN severity TEXT DEFAULT 'Low'",
                "ALTER TABLE detections ADD COLUMN review_status TEXT DEFAULT 'New'",
                "ALTER TABLE detections ADD COLUMN investigation_notes TEXT DEFAULT ''",
                "ALTER TABLE users ADD COLUMN email TEXT DEFAULT ''",
                "ALTER TABLE users ADD COLUMN avatar_path TEXT DEFAULT ''",
            ):
                try:
                    conn.execute(alter_sql)
                except sqlite3.OperationalError:
                    pass
            conn.commit()

    def _seed_defaults(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            cam_count = conn.execute("SELECT COUNT(*) FROM cameras").fetchone()[0]
            if cam_count == 0:
                conn.execute(
                    "INSERT INTO cameras (name, source, location, is_active) VALUES (?, ?, ?, ?)",
                    ("Main Webcam", "0", "Main Gate", 1),
                )

            wl_count = conn.execute("SELECT COUNT(*) FROM watchlist").fetchone()[0]
            if wl_count == 0 and self.watchlist_path.exists():
                df = pd.read_csv(self.watchlist_path, dtype=str).fillna("")
                for _, row in df.iterrows():
                    plate = row.get("plate_number", "").strip().upper()
                    if plate:
                        conn.execute(
                            """
                            INSERT OR IGNORE INTO watchlist
                            (plate_number, vehicle_type, model, color, status, notes)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (
                                plate,
                                row.get("vehicle_type", ""),
                                row.get("model", ""),
                                row.get("color", ""),
                                row.get("status", "STOLEN"),
                                row.get("notes", ""),
                            ),
                        )
            conn.commit()

    # --- Cameras ---
    def get_cameras(
        self,
        active_only: bool = False,
        user_id: Optional[int] = None,
        user_role: str = "System Administrator",
    ) -> list[dict]:
        clauses: list[str] = []
        params: list = []
        if active_only:
            clauses.append("is_active = 1")
        if user_role != "System Administrator" and user_id is not None:
            clauses.append("created_by = ?")
            params.append(int(user_id))
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT id, name, source, location, is_active, latitude, longitude, created_by, COALESCE(op_start_hour, 0), COALESCE(op_end_hour, 24), COALESCE(zone_coords, '') FROM cameras{where_sql}"
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [
            {
                "id": r[0],
                "name": r[1],
                "source": r[2],
                "location": r[3],
                "is_active": bool(r[4]),
                "latitude": r[5] if r[5] is not None else 18.5204,
                "longitude": r[6] if r[6] is not None else 73.8567,
                "created_by": r[7],
                "op_start_hour": r[8],
                "op_end_hour": r[9],
                "zone_coords": r[10],
            }
            for r in rows
        ]

    def add_camera(
        self,
        name: str,
        source: str,
        location: str,
        latitude: float = 18.5204,
        longitude: float = 73.8567,
        created_by: Optional[int] = None,
        op_start_hour: int = 0,
        op_end_hour: int = 24,
        zone_coords: str = "",
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO cameras (name, source, location, is_active, latitude, longitude, created_by, op_start_hour, op_end_hour, zone_coords) VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?)",
                (name.strip(), source.strip(), location.strip(), float(latitude), float(longitude), created_by, int(op_start_hour), int(op_end_hour), zone_coords.strip()),
            )
            conn.commit()

    def update_camera(
        self,
        cam_id: int,
        name: str,
        source: str,
        location: str,
        latitude: float = 18.5204,
        longitude: float = 73.8567,
        user_id: Optional[int] = None,
        user_role: str = "System Administrator",
        op_start_hour: int = 0,
        op_end_hour: int = 24,
        zone_coords: str = "",
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            if user_role == "System Administrator" or user_id is None:
                conn.execute(
                    "UPDATE cameras SET name = ?, source = ?, location = ?, latitude = ?, longitude = ?, op_start_hour = ?, op_end_hour = ?, zone_coords = ? WHERE id = ?",
                    (name.strip(), source.strip(), location.strip(), float(latitude), float(longitude), int(op_start_hour), int(op_end_hour), zone_coords.strip(), cam_id),
                )
            else:
                conn.execute(
                    "UPDATE cameras SET name = ?, source = ?, location = ?, latitude = ?, longitude = ?, op_start_hour = ?, op_end_hour = ?, zone_coords = ? WHERE id = ? AND created_by = ?",
                    (name.strip(), source.strip(), location.strip(), float(latitude), float(longitude), int(op_start_hour), int(op_end_hour), zone_coords.strip(), cam_id, int(user_id)),
                )
            conn.commit()

    def toggle_camera(
        self,
        cam_id: int,
        is_active: bool,
        user_id: Optional[int] = None,
        user_role: str = "System Administrator",
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            if user_role == "System Administrator" or user_id is None:
                conn.execute("UPDATE cameras SET is_active = ? WHERE id = ?", (1 if is_active else 0, cam_id))
            else:
                conn.execute(
                    "UPDATE cameras SET is_active = ? WHERE id = ? AND created_by = ?",
                    (1 if is_active else 0, cam_id, int(user_id)),
                )
            conn.commit()

    def delete_camera(
        self,
        cam_id: int,
        user_id: Optional[int] = None,
        user_role: str = "System Administrator",
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            if user_role == "System Administrator" or user_id is None:
                conn.execute("DELETE FROM cameras WHERE id = ?", (cam_id,))
            else:
                conn.execute("DELETE FROM cameras WHERE id = ? AND created_by = ?", (cam_id, int(user_id)))
            conn.commit()

    # --- Persons ---
    def upsert_person(
        self,
        full_name: str,
        address: str,
        mobile_number: str,
        organization: str,
        category: str,
        linked_plate: str,
        notes: str,
        created_by: Optional[int] = None,
    ) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO persons (
                    full_name, address, mobile_number, organization,
                    category, linked_plate, notes, created_at, created_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(full_name) DO UPDATE SET
                    address=excluded.address,
                    mobile_number=excluded.mobile_number,
                    organization=excluded.organization,
                    category=excluded.category,
                    linked_plate=excluded.linked_plate,
                    notes=excluded.notes
                """,
                (
                    full_name.strip(),
                    address.strip(),
                    mobile_number.strip(),
                    organization.strip(),
                    category.strip(),
                    re.sub(r"[^A-Z0-9]", "", linked_plate.upper()),
                    notes.strip(),
                    ts,
                    created_by,
                ),
            )
            conn.commit()
        self._backup_persons_json()

    def update_person_by_id(
        self,
        person_id: int,
        full_name: str,
        address: str,
        mobile_number: str,
        organization: str,
        category: str,
        linked_plate: str,
        notes: str,
        user_id: Optional[int] = None,
        user_role: str = "System Administrator",
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            if user_role == "System Administrator" or user_id is None:
                conn.execute(
                    """
                    UPDATE persons
                    SET full_name = ?, address = ?, mobile_number = ?, organization = ?,
                        category = ?, linked_plate = ?, notes = ?
                    WHERE id = ?
                    """,
                    (
                        full_name.strip(),
                        address.strip(),
                        mobile_number.strip(),
                        organization.strip(),
                        category.strip(),
                        re.sub(r"[^A-Z0-9]", "", linked_plate.upper()),
                        notes.strip(),
                        int(person_id),
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE persons
                    SET full_name = ?, address = ?, mobile_number = ?, organization = ?,
                        category = ?, linked_plate = ?, notes = ?
                    WHERE id = ? AND created_by = ?
                    """,
                    (
                        full_name.strip(),
                        address.strip(),
                        mobile_number.strip(),
                        organization.strip(),
                        category.strip(),
                        re.sub(r"[^A-Z0-9]", "", linked_plate.upper()),
                        notes.strip(),
                        int(person_id),
                        int(user_id),
                    ),
                )
            conn.commit()
        self._backup_persons_json()

    def _backup_persons_json(self) -> None:
        df = self.get_persons_df()
        (self.data_dir / "persons_backup.json").write_text(
            df.to_json(orient="records", indent=2), encoding="utf-8"
        )

    def get_persons_df(
        self, user_id: Optional[int] = None, user_role: str = "System Administrator"
    ) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            if user_role != "System Administrator" and user_id is not None:
                return pd.read_sql_query(
                    "SELECT * FROM persons WHERE created_by = ? ORDER BY full_name",
                    conn,
                    params=(int(user_id),),
                )
            return pd.read_sql_query("SELECT * FROM persons ORDER BY full_name", conn)

    def get_person_details(self, full_name: Optional[str] = None, plate: Optional[str] = None) -> str:
        """Return a formatted summary string for a person by name or linked plate."""
        with sqlite3.connect(self.db_path) as conn:
            row = None
            if full_name:
                row = conn.execute(
                    "SELECT full_name, category, organization, mobile_number, address, linked_plate FROM persons WHERE LOWER(full_name) = LOWER(?)",
                    (full_name.strip(),),
                ).fetchone()
            elif plate:
                cleaned = re.sub(r"[^A-Z0-9]", "", plate.upper())
                if cleaned:
                    row = conn.execute(
                        "SELECT full_name, category, organization, mobile_number, address, linked_plate FROM persons WHERE linked_plate = ?",
                        (cleaned,),
                    ).fetchone()
        if not row:
            return ""
        parts = [f"{row[0]} [{row[1]}]"]
        if row[2]:
            parts.append(f"Org: {row[2]}")
        if row[3]:
            parts.append(f"Mob: {row[3]}")
        if row[4]:
            parts.append(f"Addr: {row[4]}")
        if row[5]:
            parts.append(f"Plate: {row[5]}")
        return " | ".join(parts)

    # --- Watchlist ---
    def add_watchlist_entry(
        self,
        plate_number: str,
        vehicle_type: str,
        model: str,
        color: str,
        status: str,
        notes: str,
    ) -> None:
        plate = re.sub(r"[^A-Z0-9]", "", plate_number.upper())
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO watchlist (plate_number, vehicle_type, model, color, status, notes)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(plate_number) DO UPDATE SET
                    vehicle_type=excluded.vehicle_type,
                    model=excluded.model,
                    color=excluded.color,
                    status=excluded.status,
                    notes=excluded.notes
                """,
                (plate, vehicle_type.strip(), model.strip(), color.strip(), status.strip().upper(), notes.strip()),
            )
            conn.commit()
        self.watchlist_df = self.get_watchlist_df()
        self.watchlist_df.to_csv(self.watchlist_path, index=False)

    def get_watchlist_df(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(
                "SELECT plate_number, vehicle_type, model, color, status, notes FROM watchlist ORDER BY id DESC",
                conn,
            )

    def _load_reference_images(
        self, folder: Path
    ) -> list[tuple[str, str, np.ndarray, Optional[np.ndarray]]]:
        refs: list[tuple[str, str, np.ndarray, Optional[np.ndarray]]] = []
        if not folder.exists():
            return refs
        for img_path in folder.rglob("*"):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            resized = cv2.resize(img, (256, 256))
            hist = _compute_hsv_hist(resized)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            _, desc = self._orb.detectAndCompute(gray, None)
            model_hint = img_path.parent.name if img_path.parent != folder else img_path.stem
            refs.append((img_path.name, model_hint, hist, desc))
        return refs

    def check_plate(
        self,
        plate_text: Optional[str],
        detected_type: str,
        detected_color: Optional[str],
    ) -> MatchResult:
        if not plate_text:
            return MatchResult(alert_status="CLEAR")

        cleaned = re.sub(r"[^A-Z0-9]", "", plate_text.upper())
        if not INDIAN_PLATE_REGEX.match(cleaned):
            return MatchResult(
                alert_status="SUSPECT_FAKE_PLATE",
                matched_plate=cleaned,
                details="Invalid Indian plate syntax",
            )

        best_row = None
        best_ratio = 0.0
        for _, row in self.watchlist_df.iterrows():
            target = row["plate_number"]
            if not target:
                continue
            ratio = 1.0 if cleaned == target else SequenceMatcher(None, cleaned, target).ratio()
            if ratio >= 0.80 and ratio > best_ratio:
                best_ratio = ratio
                best_row = row

        if best_row is None:
            return MatchResult(alert_status="CLEAR", matched_plate=cleaned)

        wl_type = _normalize_vehicle_type(best_row["vehicle_type"])
        cam_type = _normalize_vehicle_type(detected_type)
        wl_color = best_row["color"].strip().lower()
        cam_color = (detected_color or "").strip().lower()

        if (wl_type and cam_type and wl_type != cam_type) or (
            wl_color and cam_color and cam_color != "unknown" and wl_color != cam_color
        ):
            return MatchResult(
                alert_status="SUSPECT_FAKE_PLATE",
                matched_plate=best_row["plate_number"],
                similarity_score=best_ratio,
                details=f"Watchlist mismatch (expected {best_row['color']} {best_row['vehicle_type']})",
            )

        wl_status = best_row["status"].strip().upper() or "SUSPECT"
        return MatchResult(
            alert_status=f"WATCHLIST_{wl_status}",
            matched_plate=best_row["plate_number"],
            similarity_score=best_ratio,
            details=best_row["notes"],
        )

    def add_vehicle(
        self,
        plate_number: str,
        vehicle_type: str,
        model_name: str,
        color: str,
        status: str,
        linked_person_id: Optional[int] = None,
        notes: str = "",
    ) -> int:
        plate = re.sub(r"[^A-Z0-9]", "", plate_number.upper())
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO vehicles (
                    plate_number, vehicle_type, model_name, color,
                    status, linked_person_id, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    plate,
                    vehicle_type.strip(),
                    model_name.strip(),
                    color.strip(),
                    status.strip(),
                    linked_person_id,
                    notes.strip(),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_vehicles_df(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query("SELECT * FROM vehicles ORDER BY id DESC", conn)

    def _load_vehicle_refs(self) -> list[dict]:
        refs: list[dict] = []
        if self.vehicles_dir.exists():
            with sqlite3.connect(self.db_path) as conn:
                rows = conn.execute(
                    "SELECT id, plate_number, model_name, status, linked_person_id FROM vehicles"
                ).fetchall()
            meta_map = {
                str(r[0]): {
                    "vehicle_id": r[0],
                    "plate": r[1],
                    "model": r[2],
                    "status": r[3],
                    "linked_person_id": r[4],
                }
                for r in rows
            }
            for img_path in self.vehicles_dir.rglob("*"):
                if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                resized = cv2.resize(img, (256, 256))
                hist = _compute_hsv_hist(resized)
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                _, desc = self._orb.detectAndCompute(gray, None)
                meta = meta_map.get(img_path.parent.name, {})
                refs.append(
                    {
                        "name": img_path.name,
                        "vehicle_id": meta.get("vehicle_id"),
                        "plate": meta.get("plate", ""),
                        "model": meta.get("model", img_path.parent.name),
                        "status": meta.get("status", "Stolen"),
                        "linked_person_id": meta.get("linked_person_id"),
                        "hist": hist,
                        "desc": desc,
                    }
                )
        return refs

    def reload_vehicle_refs(self) -> None:
        self._vehicle_refs = self._load_vehicle_refs()

    def match_stolen_vehicle(self, vehicle_crop_bgr: np.ndarray) -> MatchResult:
        if vehicle_crop_bgr.size == 0 or not self._vehicle_refs:
            return MatchResult(alert_status="CLEAR")

        resized = cv2.resize(vehicle_crop_bgr, (256, 256))
        hist = _compute_hsv_hist(resized)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        _, desc = self._orb.detectAndCompute(gray, None)

        best_ref: Optional[dict] = None
        best_score = 0.0

        for ref in self._vehicle_refs:
            hist_score = max(0.0, float(cv2.compareHist(hist, ref["hist"], cv2.HISTCMP_CORREL)))
            orb_score = 0.0
            if desc is not None and ref["desc"] is not None and len(desc) > 0 and len(ref["desc"]) > 0:
                matches = self._bf.match(desc, ref["desc"])
                good = [m for m in matches if m.distance < 50]
                orb_score = min(1.0, len(good) / 25.0)
            combined = 0.6 * hist_score + 0.4 * orb_score
            if combined > best_score:
                best_score = combined
                best_ref = ref

        if best_score >= 0.68 and best_ref is not None:
            return MatchResult(
                alert_status="STOLEN_VISUAL_MATCH",
                matched_file=best_ref["name"],
                matched_vehicle_id=best_ref["vehicle_id"],
                matched_model=best_ref["model"],
                matched_plate=best_ref["plate"] or None,
                linked_person_id=best_ref["linked_person_id"],
                similarity_score=best_score,
                details=f"Visual match: {best_ref['model']} ({best_score:.2f})",
            )
        return MatchResult(alert_status="CLEAR", similarity_score=best_score)

    def log_detection(
        self,
        location: str,
        camera_name: str,
        engine_mode: str,
        category: str,
        vehicle_type: str = "",
        vehicle_description: str = "",
        color: str = "",
        plate_number: str = "",
        person_name: str = "",
        person_details: str = "",
        alert_type: str = "CLEAR",
        confidence: float = 0.0,
        snapshot_path: str = "",
        clip_path: str = "",
        timestamp: Optional[str] = None,
        latitude: float = 18.5204,
        longitude: float = 73.8567,
        match_status: str = "Unknown",
        occupation: str = "Unknown",
        organization: str = "",
        person_id: Optional[int] = None,
        vehicle_id: Optional[int] = None,
        created_by: Optional[int] = None,
        face_crop_path: str = "",
        observed_activity: str = "Normal Entry",
        upper_body_color: str = "",
        arrival_mode: str = "On Foot",
        start_time: str = "",
        end_time: str = "",
        duration_sec: float = 0.0,
        severity: str = "Low",
    ) -> None:
        ts = timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO detections (
                    timestamp, location, camera_name, engine_mode, category,
                    vehicle_type, vehicle_description, color, plate_number,
                    person_name, person_details, alert_type, confidence,
                    snapshot_path, clip_path, latitude, longitude,
                    match_status, occupation, organization, person_id, vehicle_id, created_by,
                    face_crop_path, observed_activity, upper_body_color, arrival_mode,
                    start_time, end_time, duration_sec, severity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    location,
                    camera_name,
                    engine_mode,
                    category,
                    vehicle_type,
                    vehicle_description,
                    color,
                    plate_number,
                    person_name,
                    person_details,
                    alert_type,
                    float(confidence),
                    snapshot_path,
                    clip_path,
                    float(latitude),
                    float(longitude),
                    match_status,
                    occupation,
                    organization,
                    person_id,
                    vehicle_id,
                    created_by,
                    face_crop_path,
                    observed_activity,
                    upper_body_color,
                    arrival_mode,
                    start_time or ts,
                    end_time or ts,
                    float(duration_sec),
                    severity,
                ),
            )
            conn.commit()

    def update_detection_review(
        self,
        event_id: int,
        review_status: str,
        investigation_notes: str,
        user_id: int,
        user_role: str,
    ) -> tuple[bool, str]:
        if review_status not in ("New", "Reviewed", "Resolved"):
            return False, "Invalid review status."
        with sqlite3.connect(self.db_path) as conn:
            if user_role == "System Administrator":
                cur = conn.execute(
                    "UPDATE detections SET review_status = ?, investigation_notes = ? WHERE id = ?",
                    (review_status, investigation_notes.strip(), int(event_id)),
                )
            else:
                cur = conn.execute(
                    "UPDATE detections SET review_status = ?, investigation_notes = ? WHERE id = ? AND created_by = ?",
                    (review_status, investigation_notes.strip(), int(event_id), int(user_id)),
                )
            conn.commit()
            if cur.rowcount == 0:
                return False, "Not authorized or event not found."
        return True, f"Updated event #{event_id} status to {review_status}."

    def clear_cctv_timeline(self, video_path: str, user_id: Optional[int] = None) -> None:
        with sqlite3.connect(self.db_path) as conn:
            if user_id is not None:
                conn.execute(
                    "DELETE FROM cctv_timeline_events WHERE video_path = ? AND created_by = ?",
                    (video_path, int(user_id)),
                )
            else:
                conn.execute("DELETE FROM cctv_timeline_events WHERE video_path = ?", (video_path,))
            conn.commit()

    def add_cctv_timeline_event(
        self,
        video_name: str,
        video_path: str,
        offset_seconds: int,
        hhmmss: str,
        real_timestamp: str,
        camera_name: str,
        location: str,
        entity_label: str,
        activity: str,
        attributes: str,
        linked_vehicle: str,
        snapshot_path: str,
        created_by: Optional[int] = None,
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO cctv_timeline_events (
                    video_name, video_path, offset_seconds, hhmmss, real_timestamp,
                    camera_name, location, entity_label, activity, attributes,
                    linked_vehicle, snapshot_path, created_by
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    video_name,
                    video_path,
                    int(offset_seconds),
                    hhmmss,
                    real_timestamp,
                    camera_name,
                    location,
                    entity_label,
                    activity,
                    attributes,
                    linked_vehicle,
                    snapshot_path,
                    created_by,
                ),
            )
            conn.commit()

    def get_cctv_timeline_events(
        self, video_path: str, user_id: Optional[int] = None, user_role: str = "System Administrator"
    ) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            if user_role != "System Administrator" and user_id is not None:
                return pd.read_sql_query(
                    "SELECT * FROM cctv_timeline_events WHERE video_path = ? AND created_by = ? ORDER BY offset_seconds ASC",
                    conn,
                    params=(video_path, int(user_id)),
                )
            return pd.read_sql_query(
                "SELECT * FROM cctv_timeline_events WHERE video_path = ? ORDER BY offset_seconds ASC",
                conn,
                params=(video_path,),
            )

    def update_latest_clip(self, camera_name: str, clip_path: str) -> None:
        """Attach a finished .mp4 clip_path to the most recent alert for this camera."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                UPDATE detections
                SET clip_path = ?
                WHERE id = (
                    SELECT id FROM detections
                    WHERE camera_name = ? AND alert_type != 'CLEAR'
                    ORDER BY id DESC LIMIT 1
                )
                """,
                (clip_path, camera_name),
            )
            conn.commit()

    def get_detections_df(
        self, user_id: Optional[int] = None, user_role: str = "System Administrator"
    ) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            if user_role != "System Administrator" and user_id is not None:
                return pd.read_sql_query(
                    "SELECT * FROM detections WHERE created_by = ? ORDER BY id DESC",
                    conn,
                    params=(int(user_id),),
                )
            return pd.read_sql_query("SELECT * FROM detections ORDER BY id DESC", conn)

    def get_detections_by_camera(
        self,
        camera_name: Optional[str] = None,
        user_id: Optional[int] = None,
        user_role: str = "System Administrator",
    ) -> pd.DataFrame:
        """Return detections filtered by camera_name and user role isolation."""
        clauses: list[str] = []
        params: list = []
        if camera_name:
            clauses.append("camera_name = ?")
            params.append(camera_name)
        if user_role != "System Administrator" and user_id is not None:
            clauses.append("created_by = ?")
            params.append(int(user_id))
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(
                f"SELECT * FROM detections{where_sql} ORDER BY id DESC",
                conn,
                params=tuple(params),
            )

    def get_recent_detections_df(
        self,
        minutes: int = 30,
        limit: int = 25,
        user_id: Optional[int] = None,
        user_role: str = "System Administrator",
    ) -> pd.DataFrame:
        """Return only recent detections within the last N minutes scoped by role."""
        with sqlite3.connect(self.db_path) as conn:
            if user_role != "System Administrator" and user_id is not None:
                return pd.read_sql_query(
                    """
                    SELECT * FROM detections
                    WHERE created_by = ?
                      AND datetime(timestamp) >= datetime('now', 'localtime', ?)
                    ORDER BY id DESC LIMIT ?
                    """,
                    conn,
                    params=(int(user_id), f"-{int(minutes)} minutes", int(limit)),
                )
            return pd.read_sql_query(
                """
                SELECT * FROM detections
                WHERE datetime(timestamp) >= datetime('now', 'localtime', ?)
                ORDER BY id DESC LIMIT ?
                """,
                conn,
                params=(f"-{int(minutes)} minutes", int(limit)),
            )

    # --- Users & Role-Based Authentication ---
    def has_admin(self) -> bool:
        """Return True if at least one System Administrator account exists."""
        with sqlite3.connect(self.db_path) as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM users WHERE role = 'System Administrator'"
            ).fetchone()[0]
        return cnt > 0

    def get_users_df(self) -> pd.DataFrame:
        with sqlite3.connect(self.db_path) as conn:
            return pd.read_sql_query(
                "SELECT id, full_name, COALESCE(NULLIF(email, ''), username) AS email, mobile_number, organization, role, created_at FROM users ORDER BY id",
                conn,
            )

    def update_user_role(self, target_user_id: int, new_role: str, caller_role: str) -> tuple[bool, str]:
        if caller_role != "System Administrator":
            return False, "Only a System Administrator can change user roles."
        if new_role not in ("System Administrator", "Field Operator"):
            return False, "Invalid role."
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, int(target_user_id)))
            conn.commit()
        return True, "User role updated."

    @staticmethod
    def _hash_password(password: str, salt_hex: str) -> str:
        return hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), 100_000
        ).hex()

    def register_user(
        self,
        full_name: str,
        email: str,
        mobile_number: str,
        organization: str,
        role: str,
        password: str,
        caller_role: Optional[str] = None,
    ) -> tuple[bool, str]:
        if role not in ("System Administrator", "Field Operator"):
            return False, "Invalid role selected."
        # Block public self-registration as System Administrator once an admin exists
        if role == "System Administrator" and self.has_admin() and caller_role != "System Administrator":
            return (
                False,
                "A System Administrator already exists. Please register as a Field Operator.",
            )
        clean_email = email.strip().lower()
        salt = secrets.token_hex(16)
        pw_hash = self._hash_password(password, salt)
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO users (
                        full_name, username, email, mobile_number, organization,
                        role, password_hash, salt, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        full_name.strip(),
                        clean_email,
                        clean_email,
                        mobile_number.strip(),
                        organization.strip(),
                        role,
                        pw_hash,
                        salt,
                        ts,
                    ),
                )
                conn.commit()
            return True, "Registration successful. Please sign in with your Email ID."
        except sqlite3.IntegrityError:
            return False, "An account with this Email ID already exists."

    def authenticate_user(self, email: str, password: str) -> Optional[dict]:
        clean_email = email.strip().lower()
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT id, full_name, COALESCE(NULLIF(email, ''), username),
                       mobile_number, organization, role, password_hash, salt,
                       COALESCE(avatar_path, '')
                FROM users
                WHERE LOWER(email) = ? OR LOWER(username) = ?
                """,
                (clean_email, clean_email),
            ).fetchone()
        if not row:
            return None
        expected_hash = self._hash_password(password, row[7])
        if secrets.compare_digest(expected_hash, row[6]):
            return {
                "id": row[0],
                "full_name": row[1],
                "email": row[2],
                "mobile_number": row[3],
                "organization": row[4],
                "role": row[5],
                "avatar_path": row[8],
            }
        return None

    def update_user_profile(
        self,
        user_id: int,
        full_name: str,
        mobile_number: str,
        organization: str,
        avatar_path: Optional[str] = None,
    ) -> Optional[dict]:
        with sqlite3.connect(self.db_path) as conn:
            if avatar_path is not None:
                conn.execute(
                    "UPDATE users SET full_name = ?, mobile_number = ?, organization = ?, avatar_path = ? WHERE id = ?",
                    (full_name.strip(), mobile_number.strip(), organization.strip(), avatar_path, int(user_id)),
                )
            else:
                conn.execute(
                    "UPDATE users SET full_name = ?, mobile_number = ?, organization = ? WHERE id = ?",
                    (full_name.strip(), mobile_number.strip(), organization.strip(), int(user_id)),
                )
            conn.commit()
            row = conn.execute(
                "SELECT id, full_name, COALESCE(NULLIF(email, ''), username), mobile_number, organization, role, COALESCE(avatar_path, '') FROM users WHERE id = ?",
                (int(user_id),),
            ).fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "full_name": row[1],
            "email": row[2],
            "mobile_number": row[3],
            "organization": row[4],
            "role": row[5],
            "avatar_path": row[6],
        }

    def delete_user_account(self, user_id: int) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM users WHERE id = ?", (int(user_id),))
            conn.commit()

    def delete_detection_by_id(
        self, event_id: int, user_id: int, user_role: str
    ) -> tuple[bool, str]:
        """Delete a single detection log (and its local snapshot/face crop if owned)."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT snapshot_path, face_crop_path, created_by FROM detections WHERE id = ?",
                (int(event_id),),
            ).fetchone()
            if not row:
                return False, "Event not found."
            if user_role != "System Administrator" and row[2] != int(user_id):
                return False, "You can only delete logs created by your own account."
            conn.execute("DELETE FROM detections WHERE id = ?", (int(event_id),))
            conn.commit()
        for p_str in (row[0], row[1]):
            if p_str:
                try:
                    Path(p_str).unlink(missing_ok=True)
                except Exception:
                    pass
        return True, f"Deleted event #{event_id}."

    def clear_alert_logs(
        self,
        user_id: int,
        user_role: str,
        older_than_days: Optional[int] = None,
    ) -> tuple[bool, int, str]:
        """Role-enforced alert log deletion."""
        if user_role not in ("System Administrator", "Field Operator"):
            return False, 0, "Unauthorized role."
        with sqlite3.connect(self.db_path) as conn:
            if user_role == "System Administrator":
                if older_than_days is not None:
                    cur = conn.execute(
                        "DELETE FROM detections WHERE alert_type != 'CLEAR' AND datetime(timestamp) < datetime('now', 'localtime', ?)",
                        (f"-{int(older_than_days)} days",),
                    )
                else:
                    cur = conn.execute("DELETE FROM detections WHERE alert_type != 'CLEAR'")
            else:
                cur = conn.execute(
                    "DELETE FROM detections WHERE alert_type != 'CLEAR' AND created_by = ?",
                    (int(user_id),),
                )
            conn.commit()
            return True, int(cur.rowcount), "Logs cleared."
