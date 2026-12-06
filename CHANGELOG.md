# Changelog

## [2.0.0] - 2026-12-06

### Added
- Modular `src/ewaste_vision/` architecture (`detection`, `classification`, `recommendations`, `analytics`, `reporting`, `database`, `utils`, `services`).
- Centralized `.env` configuration via `config/settings.py` and `.env.example`.
- SQLite persistence (`detection_sessions`, `detections`) with search, category filter, inspection, deletion, and CSV export.
- Multi-section Streamlit dashboard (`Overview`, `AI Detection`, `Batch Processing`, `Analytics Dashboard`, `Knowledge Center`, `Smart Recommendations`, `Detection History`, `Report Center`, `About Project`).
- Explicit unknown/unsupported object handling and image quality validation.
- Unit test suite (`tests/`) with mocked YOLO/Roboflow responses, Ruff linting, and GitHub Actions CI.
- Comprehensive technical documentation (`docs/`) and Mermaid architecture diagrams (`assets/diagrams/`).

## [1.0.0] - 2026-12-05

### Added
- Initial extraction of `app.py` and `ewaste_pipeline.py` from `E-waste.ipynb` with dual-model YOLO11n + Roboflow detection and CSV/PDF reporting.
