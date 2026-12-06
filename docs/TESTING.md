# Testing & Code Quality

## Running Tests

Install development dependencies and run `pytest`:

```bash
pip install -r requirements-dev.txt
pytest -v
```

## Test Coverage Areas

- `tests/test_bbox_utils.py`: Bounding box normalization (list, Roboflow center format), clipping, and IoU math.
- `tests/test_class_mapping.py`: Label normalization and `Unknown / Unsupported` fallback.
- `tests/test_detection_merger.py`: Source deduplication, class-aware IoU merging, and non-inflation of confidence.
- `tests/test_verification.py`: Verification status assignment (`Verified by multiple models`, `Detected by a single model`, `Low confidence`, `Needs manual verification`).
- `tests/test_recommendations.py`: Knowledge base lookup, battery/data warnings, and unknown-object handling.
- `tests/test_reporting.py`: CSV DataFrame structure, CSV file export, and ReportLab PDF generation.
- `tests/test_validators.py`: Image size, format, dimension, and corruption checks.
- `tests/test_database_and_pipeline.py`: SQLite CRUD (`HistoryRepository`) and end-to-end `run_detection_pipeline` with mocked YOLO/Roboflow responses.

## Linting

```bash
ruff check app.py config src tests
```

## Offline Guarantee

All unit tests mock YOLO and Roboflow responses and do not require an API key or network access.
