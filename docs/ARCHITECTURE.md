# System Architecture — E-Waste Vision AI

## Overview

E-Waste Vision AI follows a layered, modular Python architecture that separates the Streamlit presentation layer from computer vision inference, domain knowledge, SQLite persistence, and report generation.

```mermaid
flowchart LR
    UI["Streamlit UI (app.py)"] --> SVC["DetectionService (services/)"]
    UI --> REPO["HistoryRepository (database/)"]
    UI --> AN["Analytics & Plotly (analytics/)"]
    UI --> REP["CSV & PDF Reports (reporting/)"]
    SVC --> VAL["Image Validators (utils/)"]
    SVC --> PIPE["Detection Pipeline (detection/)"]
    PIPE --> YOLO["YOLO11n (Full + Tiled)"]
    PIPE --> RF["Roboflow API (Full + Adaptive)"]
    PIPE --> MERGE["Class-Aware IoU Merger"]
    MERGE --> VER["Verification & Classifier"]
    VER --> DB["E-Waste Knowledge Base (recommendations/)"]
    SVC --> REPO
    REPO --> SQLITE[("SQLite DB")]
```

## Module Responsibilities

| Package / File | Responsibility |
| :--- | :--- |
| `app.py` | Streamlit entry point, navigation, sidebar configuration, and UI rendering |
| `config/settings.py` | Environment-based `Settings` dataclass loaded via `python-dotenv` |
| `src/ewaste_vision/detection/` | YOLO11n inference, Roboflow REST client, tiled/adaptive inference, IoU merging, verification |
| `src/ewaste_vision/classification/` | Class name normalization and mapping to canonical e-waste labels (`Unknown / Unsupported` fallback) |
| `src/ewaste_vision/recommendations/` | 28-device `EWASTE_DATABASE` and rule-based reuse/repair/recycling/safety engine |
| `src/ewaste_vision/analytics/` | Summary statistics, model comparison metrics, and Plotly visualizations |
| `src/ewaste_vision/reporting/` | Structured CSV dataframe builder and ReportLab PDF report generator |
| `src/ewaste_vision/database/` | SQLite schema initialization (`db.py`) and parameterized CRUD (`history_repository.py`) |
| `src/ewaste_vision/services/` | `DetectionService` coordinating validation, pipeline execution, annotation, and history persistence |
| `src/ewaste_vision/utils/` | Bounding box math, image validation, tiling grid, annotation rendering, and logging |
