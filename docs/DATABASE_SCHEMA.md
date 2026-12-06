# Database Schema — SQLite Detection History

Local detection history is stored in SQLite (default path: `data/ewaste_history.db`, configurable via `DATABASE_PATH`).

## ER Diagram

```mermaid
erDiagram
    DETECTION_SESSIONS ||--o{ DETECTIONS : contains
    DETECTION_SESSIONS {
        TEXT session_id PK
        TEXT created_at
        TEXT image_filename
        INTEGER image_width
        INTEGER image_height
        INTEGER object_count
        TEXT categories_json
        TEXT retained_image_path
    }
    DETECTIONS {
        INTEGER id PK
        TEXT session_id FK
        INTEGER object_id
        TEXT raw_class
        TEXT ewaste_name
        TEXT category
        REAL confidence
        TEXT verification_status
        INTEGER model_agreement
        TEXT sources_json
        TEXT bbox_json
    }
```

## Tables & Indexes

- **`detection_sessions`**: Stores one row per analyzed image (`session_id` primary key, UTC timestamp, filename, dimensions, object count, JSON category list, optional `retained_image_path`).
- **`detections`**: Stores individual detected objects linked to `detection_sessions(session_id)` with `ON DELETE CASCADE`.
- **Indexes:** `idx_sessions_created_at`, `idx_detections_session_id`, `idx_detections_category`.

## Data Retention

Uploaded and annotated images are **not** saved to disk by default (`RETAIN_UPLOADED_IMAGES=false`). Only structured metadata is persisted in SQLite unless retention is explicitly enabled.
