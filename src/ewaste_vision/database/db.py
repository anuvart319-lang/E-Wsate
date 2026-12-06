"""SQLite database initialization and connection management."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS detection_sessions (
    session_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    image_filename TEXT NOT NULL,
    image_width INTEGER NOT NULL DEFAULT 0,
    image_height INTEGER NOT NULL DEFAULT 0,
    object_count INTEGER NOT NULL DEFAULT 0,
    categories_json TEXT NOT NULL DEFAULT '[]',
    retained_image_path TEXT
);

CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    object_id INTEGER NOT NULL,
    raw_class TEXT NOT NULL,
    ewaste_name TEXT NOT NULL,
    category TEXT NOT NULL,
    confidence REAL NOT NULL,
    verification_status TEXT NOT NULL,
    model_agreement INTEGER NOT NULL DEFAULT 0,
    sources_json TEXT NOT NULL DEFAULT '[]',
    bbox_json TEXT NOT NULL DEFAULT '[]',
    FOREIGN KEY (session_id) REFERENCES detection_sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_sessions_created_at
    ON detection_sessions(created_at DESC);

CREATE INDEX IF NOT EXISTS idx_detections_session_id
    ON detections(session_id);

CREATE INDEX IF NOT EXISTS idx_detections_category
    ON detections(category);
"""


def get_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite connection with row factory and foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path) -> None:
    """Initialize SQLite tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
