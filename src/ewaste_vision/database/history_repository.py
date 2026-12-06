"""Repository for saving, querying, and deleting detection history in SQLite."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.ewaste_vision.database.db import get_connection, init_db


class HistoryRepository:
    """Data access layer for detection sessions and individual detections."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def save_session(
        self,
        image_filename: str,
        detections: list[dict[str, Any]],
        image_width: int = 0,
        image_height: int = 0,
        retained_image_path: str | None = None,
        session_id: str | None = None,
    ) -> str:
        """Persist a detection session and all associated detections."""
        sid = session_id or uuid.uuid4().hex[:12]
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        categories = sorted({str(d.get("category", "Unknown / Unsupported")) for d in detections})

        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO detection_sessions (
                    session_id, created_at, image_filename, image_width,
                    image_height, object_count, categories_json, retained_image_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    created_at,
                    image_filename,
                    int(image_width),
                    int(image_height),
                    len(detections),
                    json.dumps(categories),
                    retained_image_path,
                ),
            )
            for idx, det in enumerate(detections, start=1):
                conn.execute(
                    """
                    INSERT INTO detections (
                        session_id, object_id, raw_class, ewaste_name, category,
                        confidence, verification_status, model_agreement,
                        sources_json, bbox_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        sid,
                        int(det.get("object_id", idx)),
                        str(det.get("raw_class", "")),
                        str(det.get("ewaste_name", "Unknown / Unsupported")),
                        str(det.get("category", "Unknown / Unsupported")),
                        float(det.get("confidence", 0.0)),
                        str(det.get("verification_status", "Needs manual verification")),
                        1 if det.get("model_agreement") else 0,
                        json.dumps(det.get("sources") or []),
                        json.dumps(det.get("bbox") or []),
                    ),
                )
        return sid

    def list_sessions(
        self,
        search_query: str = "",
        category_filter: str = "All",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return stored detection sessions matching optional search and category filters."""
        sql = "SELECT * FROM detection_sessions WHERE 1=1"
        params: list[Any] = []

        if search_query.strip():
            like = f"%{search_query.strip()}%"
            sql += " AND (image_filename LIKE ? OR session_id LIKE ? OR categories_json LIKE ?)"
            params.extend([like, like, like])

        if category_filter and category_filter != "All":
            sql += " AND categories_json LIKE ?"
            params.append(f'%"{category_filter}"%')

        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(int(limit))

        with get_connection(self.db_path) as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["categories"] = json.loads(item.pop("categories_json", "[]"))
            results.append(item)
        return results

    def get_session_details(self, session_id: str) -> dict[str, Any] | None:
        """Fetch a single session and all its detection rows."""
        with get_connection(self.db_path) as conn:
            session_row = conn.execute(
                "SELECT * FROM detection_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if session_row is None:
                return None

            det_rows = conn.execute(
                "SELECT * FROM detections WHERE session_id = ? ORDER BY object_id ASC",
                (session_id,),
            ).fetchall()

        session = dict(session_row)
        session["categories"] = json.loads(session.pop("categories_json", "[]"))
        detections: list[dict[str, Any]] = []
        for r in det_rows:
            d = dict(r)
            d["sources"] = json.loads(d.pop("sources_json", "[]"))
            d["bbox"] = json.loads(d.pop("bbox_json", "[]"))
            d["model_agreement"] = bool(d["model_agreement"])
            detections.append(d)
        session["detections"] = detections
        return session

    def delete_session(self, session_id: str) -> bool:
        """Delete a session (and its cascaded detections) by ID."""
        with get_connection(self.db_path) as conn:
            cur = conn.execute(
                "DELETE FROM detection_sessions WHERE session_id = ?",
                (session_id,),
            )
            return cur.rowcount > 0

    def get_aggregate_stats(self) -> dict[str, int]:
        """Return total processed sessions and total detected objects across history."""
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sessions,
                    COALESCE(SUM(object_count), 0) AS total_objects
                FROM detection_sessions
                """
            ).fetchone()
        return {
            "total_sessions": int(row["total_sessions"]),
            "total_objects": int(row["total_objects"]),
        }

    def export_all_detections(self) -> list[dict[str, Any]]:
        """Export all historical detections joined with session metadata."""
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT
                    s.session_id,
                    s.created_at,
                    s.image_filename,
                    d.object_id,
                    d.raw_class,
                    d.ewaste_name,
                    d.category,
                    d.confidence,
                    d.verification_status,
                    d.model_agreement,
                    d.sources_json
                FROM detections d
                JOIN detection_sessions s ON d.session_id = s.session_id
                ORDER BY s.created_at DESC, d.object_id ASC
                """
            ).fetchall()

        exported: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["sources"] = ", ".join(json.loads(item.pop("sources_json", "[]")))
            item["model_agreement"] = bool(item["model_agreement"])
            exported.append(item)
        return exported
