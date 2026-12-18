"""SQLite persistence layer for SUBSURFACE AI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from subsurface.config import DB_PATH, ensure_directories


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class DatabaseManager:
    """Thread-safe SQLite manager storing projects, scans, detections, verifications, routes, and evaluations."""

    def __init__(self, db_path: Path | str = DB_PATH) -> None:
        self.db_path = Path(db_path)
        ensure_directories()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    location TEXT DEFAULT '',
                    description TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL,
                    scan_name TEXT NOT NULL,
                    dataset_type TEXT NOT NULL DEFAULT 'real',
                    original_path TEXT NOT NULL,
                    processed_path TEXT DEFAULT '',
                    width_px INTEGER NOT NULL,
                    height_px INTEGER NOT NULL,
                    scan_order INTEGER NOT NULL DEFAULT 1,
                    survey_line_y_m REAL NOT NULL DEFAULT 0.0,
                    scan_length_m REAL NOT NULL DEFAULT 10.0,
                    time_window_ns REAL NOT NULL DEFAULT 60.0,
                    time_zero_ns REAL NOT NULL DEFAULT 2.0,
                    soil_type TEXT NOT NULL DEFAULT 'Moist Loam Soil (eps_r = 12.0)',
                    soil_permittivity REAL NOT NULL DEFAULT 12.0,
                    velocity_m_per_ns REAL NOT NULL DEFAULT 0.08654,
                    is_calibrated INTEGER NOT NULL DEFAULT 0,
                    gps_start_lat REAL,
                    gps_start_lon REAL,
                    gps_end_lat REAL,
                    gps_end_lon REAL,
                    gps_elevation_m REAL,
                    quality_score REAL,
                    quality_grade TEXT,
                    quality_details_json TEXT DEFAULT '{}',
                    preprocess_params_json TEXT DEFAULT '{}',
                    notes TEXT DEFAULT '',
                    file_hash TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    scan_id INTEGER NOT NULL,
                    utility_class TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    bbox_x1 REAL NOT NULL,
                    bbox_y1 REAL NOT NULL,
                    bbox_x2 REAL NOT NULL,
                    bbox_y2 REAL NOT NULL,
                    center_x_px REAL NOT NULL,
                    apex_y_px REAL NOT NULL,
                    horizontal_pos_m REAL NOT NULL,
                    survey_y_m REAL NOT NULL DEFAULT 0.0,
                    travel_time_ns REAL NOT NULL,
                    estimated_depth_m REAL NOT NULL,
                    depth_uncertainty_m REAL NOT NULL DEFAULT 0.0,
                    is_calibrated INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'yolo11',
                    model_name TEXT DEFAULT '',
                    verification_status TEXT NOT NULL DEFAULT 'pending',
                    verified_by TEXT DEFAULT '',
                    verification_notes TEXT DEFAULT '',
                    gps_lat REAL,
                    gps_lon REAL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY(scan_id) REFERENCES scans(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS verification_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detection_id INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    old_class TEXT NOT NULL,
                    new_class TEXT NOT NULL,
                    old_bbox_json TEXT NOT NULL,
                    new_bbox_json TEXT NOT NULL,
                    old_status TEXT NOT NULL,
                    new_status TEXT NOT NULL,
                    reviewer TEXT NOT NULL DEFAULT 'Engineer',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(detection_id) REFERENCES detections(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS model_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    model_origin TEXT NOT NULL,
                    dataset_type TEXT NOT NULL,
                    dataset_name TEXT NOT NULL,
                    precision_score REAL NOT NULL,
                    recall_score REAL NOT NULL,
                    f1_score REAL NOT NULL,
                    map50 REAL NOT NULL,
                    map50_95 REAL NOT NULL,
                    per_class_json TEXT DEFAULT '{}',
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS risk_assessments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL,
                    zone_name TEXT NOT NULL,
                    x_min_m REAL NOT NULL,
                    x_max_m REAL NOT NULL,
                    y_min_m REAL NOT NULL,
                    y_max_m REAL NOT NULL,
                    excavation_depth_m REAL NOT NULL,
                    buffer_m REAL NOT NULL,
                    overall_risk TEXT NOT NULL,
                    conflicts_json TEXT NOT NULL,
                    recommendations_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS camera_captures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL,
                    camera_index INTEGER NOT NULL DEFAULT 0,
                    image_path TEXT NOT NULL,
                    width_px INTEGER NOT NULL,
                    height_px INTEGER NOT NULL,
                    purpose TEXT NOT NULL DEFAULT 'surface_monitoring',
                    notes TEXT DEFAULT '',
                    captured_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS near_miss_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id INTEGER NOT NULL,
                    scan_id INTEGER,
                    detection_id INTEGER,
                    utility_class TEXT NOT NULL,
                    estimated_clearance_m REAL NOT NULL,
                    stop_threshold_m REAL NOT NULL,
                    estimated_depth_m REAL NOT NULL,
                    is_calibrated INTEGER NOT NULL DEFAULT 0,
                    severity TEXT NOT NULL DEFAULT 'STOP',
                    reason TEXT NOT NULL,
                    buzzer_triggered INTEGER NOT NULL DEFAULT 0,
                    buzzer_channel TEXT DEFAULT 'none',
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(project_id) REFERENCES projects(id) ON DELETE CASCADE
                );
                """
            )
            # Backward-compatible migration for existing databases
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(scans)").fetchall()}
            if "file_hash" not in cols:
                conn.execute("ALTER TABLE scans ADD COLUMN file_hash TEXT DEFAULT ''")

            # Ensure a default workspace project exists
            existing = conn.execute("SELECT id FROM projects LIMIT 1").fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO projects (name, location, description, created_at) VALUES (?, ?, ?, ?)",
                    (
                        "Default Subsurface Survey",
                        "Campus Utility Corridor A",
                        "Primary academic engineering GPR inspection workspace.",
                        _utc_now(),
                    ),
                )

    # ---------------- Projects ----------------
    def list_projects(self) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM projects ORDER BY id ASC").fetchall()
            return [dict(r) for r in rows]

    def create_project(self, name: str, location: str = "", description: str = "") -> int:
        with self.connection() as conn:
            cur = conn.execute(
                "INSERT INTO projects (name, location, description, created_at) VALUES (?, ?, ?, ?)",
                (name.strip(), location.strip(), description.strip(), _utc_now()),
            )
            return int(cur.lastrowid)

    # ---------------- Scans ----------------
    def add_scan(
        self,
        project_id: int,
        scan_name: str,
        original_path: str,
        width_px: int,
        height_px: int,
        dataset_type: str = "real",
        scan_order: int = 1,
        survey_line_y_m: float = 0.0,
        scan_length_m: float = 10.0,
        time_window_ns: float = 60.0,
        time_zero_ns: float = 2.0,
        soil_type: str = "Moist Loam Soil (eps_r = 12.0)",
        soil_permittivity: float = 12.0,
        velocity_m_per_ns: float = 0.08654,
        is_calibrated: bool = False,
        gps_start_lat: Optional[float] = None,
        gps_start_lon: Optional[float] = None,
        gps_end_lat: Optional[float] = None,
        gps_end_lon: Optional[float] = None,
        gps_elevation_m: Optional[float] = None,
        quality_score: Optional[float] = None,
        quality_grade: Optional[str] = None,
        quality_details: Optional[Dict[str, Any]] = None,
        notes: str = "",
        file_hash: str = "",
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO scans (
                    project_id, scan_name, dataset_type, original_path, width_px, height_px,
                    scan_order, survey_line_y_m, scan_length_m, time_window_ns, time_zero_ns,
                    soil_type, soil_permittivity, velocity_m_per_ns, is_calibrated,
                    gps_start_lat, gps_start_lon, gps_end_lat, gps_end_lon, gps_elevation_m,
                    quality_score, quality_grade, quality_details_json, notes, file_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    scan_name,
                    dataset_type,
                    original_path,
                    width_px,
                    height_px,
                    scan_order,
                    survey_line_y_m,
                    scan_length_m,
                    time_window_ns,
                    time_zero_ns,
                    soil_type,
                    soil_permittivity,
                    velocity_m_per_ns,
                    1 if is_calibrated else 0,
                    gps_start_lat,
                    gps_start_lon,
                    gps_end_lat,
                    gps_end_lon,
                    gps_elevation_m,
                    quality_score,
                    quality_grade,
                    json.dumps(quality_details or {}),
                    notes,
                    file_hash,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def find_duplicate_scan(self, project_id: int, file_hash: str) -> Optional[Dict[str, Any]]:
        """Check whether an identical scan content hash already exists in the project."""
        if not file_hash:
            return None
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM scans WHERE project_id = ? AND file_hash = ? LIMIT 1",
                (project_id, file_hash),
            ).fetchone()
            return self._parse_scan(row) if row else None

    def list_scans(self, project_id: int) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM scans WHERE project_id = ? ORDER BY scan_order ASC, id ASC",
                (project_id,),
            ).fetchall()
            return [self._parse_scan(r) for r in rows]

    def get_scan(self, scan_id: int) -> Optional[Dict[str, Any]]:
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
            return self._parse_scan(row) if row else None

    def _parse_scan(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["is_calibrated"] = bool(d["is_calibrated"])
        d["quality_details"] = json.loads(d.get("quality_details_json") or "{}")
        d["preprocess_params"] = json.loads(d.get("preprocess_params_json") or "{}")
        return d

    def update_scan_preprocessing(
        self, scan_id: int, processed_path: str, params: Dict[str, Any]
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE scans SET processed_path = ?, preprocess_params_json = ? WHERE id = ?",
                (processed_path, json.dumps(params), scan_id),
            )

    def update_scan_quality(
        self, scan_id: int, score: float, grade: str, details: Dict[str, Any]
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                "UPDATE scans SET quality_score = ?, quality_grade = ?, quality_details_json = ? WHERE id = ?",
                (score, grade, json.dumps(details), scan_id),
            )

    def update_scan_calibration(
        self,
        scan_id: int,
        scan_length_m: float,
        time_window_ns: float,
        time_zero_ns: float,
        soil_type: str,
        soil_permittivity: float,
        velocity_m_per_ns: float,
        survey_line_y_m: float,
        scan_order: int,
        is_calibrated: bool,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE scans SET
                    scan_length_m = ?, time_window_ns = ?, time_zero_ns = ?,
                    soil_type = ?, soil_permittivity = ?, velocity_m_per_ns = ?,
                    survey_line_y_m = ?, scan_order = ?, is_calibrated = ?
                WHERE id = ?
                """,
                (
                    scan_length_m,
                    time_window_ns,
                    time_zero_ns,
                    soil_type,
                    soil_permittivity,
                    velocity_m_per_ns,
                    survey_line_y_m,
                    scan_order,
                    1 if is_calibrated else 0,
                    scan_id,
                ),
            )

    def update_scan_gps(
        self,
        scan_id: int,
        gps_start_lat: Optional[float],
        gps_start_lon: Optional[float],
        gps_end_lat: Optional[float],
        gps_end_lon: Optional[float],
        gps_elevation_m: Optional[float] = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE scans SET
                    gps_start_lat = ?, gps_start_lon = ?,
                    gps_end_lat = ?, gps_end_lon = ?, gps_elevation_m = ?
                WHERE id = ?
                """,
                (gps_start_lat, gps_start_lon, gps_end_lat, gps_end_lon, gps_elevation_m, scan_id),
            )

    def delete_scan(self, scan_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))

    # ---------------- Detections ----------------
    def add_detection(self, det: Dict[str, Any]) -> int:
        now = _utc_now()
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO detections (
                    scan_id, utility_class, confidence,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                    center_x_px, apex_y_px, horizontal_pos_m, survey_y_m,
                    travel_time_ns, estimated_depth_m, depth_uncertainty_m,
                    is_calibrated, source, model_name, verification_status,
                    verified_by, verification_notes, gps_lat, gps_lon,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    det["scan_id"],
                    det["utility_class"],
                    float(det["confidence"]),
                    float(det["bbox_x1"]),
                    float(det["bbox_y1"]),
                    float(det["bbox_x2"]),
                    float(det["bbox_y2"]),
                    float(det["center_x_px"]),
                    float(det["apex_y_px"]),
                    float(det["horizontal_pos_m"]),
                    float(det.get("survey_y_m", 0.0)),
                    float(det["travel_time_ns"]),
                    float(det["estimated_depth_m"]),
                    float(det.get("depth_uncertainty_m", 0.0)),
                    1 if det.get("is_calibrated", False) else 0,
                    det.get("source", "yolo11"),
                    det.get("model_name", ""),
                    det.get("verification_status", "pending"),
                    det.get("verified_by", ""),
                    det.get("verification_notes", ""),
                    det.get("gps_lat"),
                    det.get("gps_lon"),
                    now,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def clear_ai_detections_for_scan(self, scan_id: int) -> None:
        """Remove unverified AI detections for a scan before re-running inference, preserving manual/verified items."""
        with self.connection() as conn:
            conn.execute(
                "DELETE FROM detections WHERE scan_id = ? AND source = 'yolo11' AND verification_status = 'pending'",
                (scan_id,),
            )

    def list_detections_for_scan(self, scan_id: int, include_rejected: bool = True) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            sql = "SELECT * FROM detections WHERE scan_id = ?"
            if not include_rejected:
                sql += " AND verification_status != 'rejected'"
            sql += " ORDER BY horizontal_pos_m ASC"
            rows = conn.execute(sql, (scan_id,)).fetchall()
            return [self._parse_detection(r) for r in rows]

    def list_detections_for_project(
        self, project_id: int, include_rejected: bool = False
    ) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            sql = """
                SELECT d.*, s.scan_name, s.scan_order, s.dataset_type, s.width_px, s.height_px,
                       s.gps_start_lat, s.gps_start_lon, s.gps_end_lat, s.gps_end_lon
                FROM detections d
                JOIN scans s ON d.scan_id = s.id
                WHERE s.project_id = ?
            """
            if not include_rejected:
                sql += " AND d.verification_status != 'rejected'"
            sql += " ORDER BY s.scan_order ASC, d.horizontal_pos_m ASC"
            rows = conn.execute(sql, (project_id,)).fetchall()
            return [self._parse_detection(r) for r in rows]

    def _parse_detection(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        d["is_calibrated"] = bool(d["is_calibrated"])
        return d

    def update_detection_geometry(
        self,
        detection_id: int,
        horizontal_pos_m: float,
        survey_y_m: float,
        travel_time_ns: float,
        estimated_depth_m: float,
        depth_uncertainty_m: float,
        is_calibrated: bool,
        gps_lat: Optional[float] = None,
        gps_lon: Optional[float] = None,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE detections SET
                    horizontal_pos_m = ?, survey_y_m = ?, travel_time_ns = ?,
                    estimated_depth_m = ?, depth_uncertainty_m = ?, is_calibrated = ?,
                    gps_lat = ?, gps_lon = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    horizontal_pos_m,
                    survey_y_m,
                    travel_time_ns,
                    estimated_depth_m,
                    depth_uncertainty_m,
                    1 if is_calibrated else 0,
                    gps_lat,
                    gps_lon,
                    _utc_now(),
                    detection_id,
                ),
            )

    def verify_detection(
        self,
        detection_id: int,
        action: str,
        new_class: Optional[str] = None,
        new_bbox: Optional[List[float]] = None,
        reviewer: str = "Engineer",
        notes: str = "",
        updated_physics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Apply Confirm, Reject, or Correct action and append immutable verification_history record."""
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM detections WHERE id = ?", (detection_id,)).fetchone()
            if row is None:
                raise ValueError(f"Detection {detection_id} not found")
            old = dict(row)
            old_bbox = [old["bbox_x1"], old["bbox_y1"], old["bbox_x2"], old["bbox_y2"]]
            final_bbox = new_bbox if new_bbox is not None else old_bbox
            final_class = new_class if new_class is not None else old["utility_class"]
            status_map = {
                "confirm": "confirmed",
                "reject": "rejected",
                "correct": "corrected",
            }
            new_status = status_map.get(action, "confirmed")

            center_x_px = (final_bbox[0] + final_bbox[2]) / 2.0
            apex_y_px = final_bbox[1] + 0.18 * max(1.0, final_bbox[3] - final_bbox[1])

            horiz_m = updated_physics["horizontal_pos_m"] if updated_physics else old["horizontal_pos_m"]
            t_ns = updated_physics["travel_time_ns"] if updated_physics else old["travel_time_ns"]
            depth_m = updated_physics["estimated_depth_m"] if updated_physics else old["estimated_depth_m"]
            uncert_m = updated_physics["depth_uncertainty_m"] if updated_physics else old["depth_uncertainty_m"]

            conn.execute(
                """
                UPDATE detections SET
                    utility_class = ?, bbox_x1 = ?, bbox_y1 = ?, bbox_x2 = ?, bbox_y2 = ?,
                    center_x_px = ?, apex_y_px = ?, horizontal_pos_m = ?, travel_time_ns = ?,
                    estimated_depth_m = ?, depth_uncertainty_m = ?,
                    verification_status = ?, verified_by = ?, verification_notes = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    final_class,
                    final_bbox[0],
                    final_bbox[1],
                    final_bbox[2],
                    final_bbox[3],
                    center_x_px,
                    apex_y_px,
                    horiz_m,
                    t_ns,
                    depth_m,
                    uncert_m,
                    new_status,
                    reviewer,
                    notes,
                    _utc_now(),
                    detection_id,
                ),
            )
            conn.execute(
                """
                INSERT INTO verification_history (
                    detection_id, action, old_class, new_class,
                    old_bbox_json, new_bbox_json, old_status, new_status,
                    reviewer, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    detection_id,
                    action,
                    old["utility_class"],
                    final_class,
                    json.dumps(old_bbox),
                    json.dumps(final_bbox),
                    old["verification_status"],
                    new_status,
                    reviewer,
                    notes,
                    _utc_now(),
                ),
            )

    def list_verification_history(self, project_id: int) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT vh.*, s.scan_name
                FROM verification_history vh
                JOIN detections d ON vh.detection_id = d.id
                JOIN scans s ON d.scan_id = s.id
                WHERE s.project_id = ?
                ORDER BY vh.id DESC
                """,
                (project_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---------------- Model Evaluations ----------------
    def add_evaluation(
        self,
        model_name: str,
        model_origin: str,
        dataset_type: str,
        dataset_name: str,
        precision_score: float,
        recall_score: float,
        f1_score: float,
        map50: float,
        map50_95: float,
        per_class: Optional[Dict[str, Any]] = None,
        notes: str = "",
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO model_evaluations (
                    model_name, model_origin, dataset_type, dataset_name,
                    precision_score, recall_score, f1_score, map50, map50_95,
                    per_class_json, notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_name,
                    model_origin,
                    dataset_type,
                    dataset_name,
                    precision_score,
                    recall_score,
                    f1_score,
                    map50,
                    map50_95,
                    json.dumps(per_class or {}),
                    notes,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_evaluations(self) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute("SELECT * FROM model_evaluations ORDER BY id DESC").fetchall()
            res = []
            for r in rows:
                d = dict(r)
                d["per_class"] = json.loads(d.get("per_class_json") or "{}")
                res.append(d)
            return res

    # ---------------- Risk Assessments ----------------
    def save_risk_assessment(
        self,
        project_id: int,
        zone_name: str,
        x_min_m: float,
        x_max_m: float,
        y_min_m: float,
        y_max_m: float,
        excavation_depth_m: float,
        buffer_m: float,
        overall_risk: str,
        conflicts: List[Dict[str, Any]],
        recommendations: List[str],
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO risk_assessments (
                    project_id, zone_name, x_min_m, x_max_m, y_min_m, y_max_m,
                    excavation_depth_m, buffer_m, overall_risk,
                    conflicts_json, recommendations_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    project_id,
                    zone_name,
                    x_min_m,
                    x_max_m,
                    y_min_m,
                    y_max_m,
                    excavation_depth_m,
                    buffer_m,
                    overall_risk,
                    json.dumps(conflicts),
                    json.dumps(recommendations),
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_risk_assessments(self, project_id: int) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM risk_assessments WHERE project_id = ? ORDER BY id DESC",
                (project_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["conflicts"] = json.loads(d["conflicts_json"])
                d["recommendations"] = json.loads(d["recommendations_json"])
                out.append(d)
            return out

    # ---------------- Camera Captures (Surface Monitoring Only) ----------------
    def add_camera_capture(
        self,
        project_id: int,
        image_path: str,
        width_px: int,
        height_px: int,
        camera_index: int = 0,
        purpose: str = "surface_monitoring",
        notes: str = "",
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO camera_captures (
                    project_id, camera_index, image_path, width_px, height_px,
                    purpose, notes, captured_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (project_id, camera_index, image_path, width_px, height_px, purpose, notes, _utc_now()),
            )
            return int(cur.lastrowid)

    def list_camera_captures(self, project_id: int) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM camera_captures WHERE project_id = ? ORDER BY id DESC",
                (project_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_camera_capture(self, capture_id: int) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM camera_captures WHERE id = ?", (capture_id,))

    # ---------------- Near-Miss & STOP Events ----------------
    def add_near_miss_event(
        self,
        project_id: int,
        utility_class: str,
        estimated_clearance_m: float,
        stop_threshold_m: float,
        estimated_depth_m: float,
        reason: str,
        scan_id: Optional[int] = None,
        detection_id: Optional[int] = None,
        is_calibrated: bool = False,
        severity: str = "STOP",
        buzzer_triggered: bool = False,
        buzzer_channel: str = "none",
    ) -> int:
        with self.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO near_miss_events (
                    project_id, scan_id, detection_id, utility_class,
                    estimated_clearance_m, stop_threshold_m, estimated_depth_m,
                    is_calibrated, severity, reason, buzzer_triggered,
                    buzzer_channel, acknowledged, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    project_id,
                    scan_id,
                    detection_id,
                    utility_class,
                    float(estimated_clearance_m),
                    float(stop_threshold_m),
                    float(estimated_depth_m),
                    1 if is_calibrated else 0,
                    severity,
                    reason,
                    1 if buzzer_triggered else 0,
                    buzzer_channel,
                    _utc_now(),
                ),
            )
            return int(cur.lastrowid)

    def list_near_miss_events(self, project_id: int) -> List[Dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT nm.*, s.scan_name
                FROM near_miss_events nm
                LEFT JOIN scans s ON nm.scan_id = s.id
                WHERE nm.project_id = ?
                ORDER BY nm.id DESC
                """,
                (project_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["is_calibrated"] = bool(d["is_calibrated"])
                d["buzzer_triggered"] = bool(d["buzzer_triggered"])
                d["acknowledged"] = bool(d["acknowledged"])
                out.append(d)
            return out

    def acknowledge_near_miss_event(self, event_id: int) -> None:
        with self.connection() as conn:
            conn.execute("UPDATE near_miss_events SET acknowledged = 1 WHERE id = ?", (event_id,))
