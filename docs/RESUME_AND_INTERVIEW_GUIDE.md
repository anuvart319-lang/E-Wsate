# Resume & Technical Interview Guide — E-Waste Vision AI

## A. Resume Project Title

**E-Waste Vision AI — AI-Powered E-Waste Detection and Recycling Recommendation Platform**

## B. Concise Project Description

Modular computer vision web application combining pretrained YOLO11n and a Roboflow e-waste model in a tiled, adaptive multi-path pipeline with class-aware IoU merging, multi-model verification, SQLite session persistence, Plotly analytics, and automated CSV/PDF reporting.

## C. Resume Bullet Points

- Architected a modular dual-model computer vision pipeline combining **Ultralytics YOLO11n** (full-image + tiled inference) and **Roboflow Serverless** (`e-waste-dataset-r0ojc/43`, full-image + adaptive dense-region scanning) to detect and classify 28 e-waste categories.
- Implemented class-aware **Intersection over Union (IoU)** deduplication, bounding-box coordinate normalization, and transparent multi-model verification preserving genuine confidence scores and flagging unsupported objects for manual review.
- Built a 9-section **Streamlit** & **Plotly** dashboard featuring single/batch image processing, SQLite detection history (`detection_sessions` & `detections`), a searchable knowledge base, rule-based safety/data-erasure recommendations, and **ReportLab** PDF/CSV reporting.
- Engineered production-minded reliability with `python-dotenv` configuration, strict image validation, Roboflow HTTP/timeout/rate-limit handling, **29 mocked `pytest` unit tests**, **Ruff** linting, and **GitHub Actions CI**.

## D. Technologies Used

Python, Ultralytics YOLO11n, Roboflow REST API, OpenCV, Pillow, Streamlit, Plotly, Pandas, NumPy, SQLite, ReportLab, Pytest, Ruff, GitHub Actions.

---

## E. Key Technical Concepts

1. **YOLO11n:** Lightweight nano variant of Ultralytics YOLO11 used here with pretrained COCO weights for fast general electronics detection.
2. **Object Detection:** Predicting both bounding-box coordinates and class probabilities for multiple objects in an image.
3. **Roboflow:** Cloud-hosted computer vision platform serving the specialized `e-waste-dataset-r0ojc/43` model over REST.
4. **Computer Vision:** Automated extraction of structured semantic information (objects, boxes, classes) from pixel arrays.
5. **Tiled Inference:** Splitting high-resolution images into overlapping crops so small objects occupy a larger fraction of the detector input.
6. **Adaptive Inference:** Coarse-to-fine scanning that identifies dense regions from an initial pass and re-scans only those regions at higher detail.
7. **Bounding Boxes:** Axis-aligned `[x1, y1, x2, y2]` rectangles localized in pixel coordinates.
8. **Intersection over Union (IoU):** Ratio of overlap area to union area (`Area(A ∩ B) / Area(A ∪ B)`), used to match duplicate detections.
9. **Duplicate Detection Removal:** Greedy confidence-sorted merging of overlapping boxes belonging to compatible classes.
10. **Multi-Model Verification:** Recording when two independent model families detect the same object, without inflating confidence or claiming 100% accuracy.
11. **Confidence Thresholds:** Minimum score cutoffs balancing recall (finding more items) vs. precision (avoiding false positives).
12. **Streamlit:** Python framework for interactive ML dashboards with `@st.cache_resource` model caching.
13. **SQLite:** Embedded relational database storing `detection_sessions` and `detections` with foreign-key cascades and parameterized SQL.
14. **Python:** Modular package design (`src/ewaste_vision/`), dataclasses, type hints, and `unittest.mock` testing.
15. **REST API Integration:** Base64 JPEG encoding and HTTP POST requests with timeouts, status-code handling, and secret isolation.

---

## F. 25 Technical Interview Questions & Answers

1. **Why use both YOLO11n and Roboflow instead of one model?**
   YOLO11n runs fast locally for common electronics (`laptop`, `cell phone`, `keyboard`, `mouse`, `tv`), while the Roboflow model specializes in e-waste items like PCBs, batteries, and cables.
2. **Did you train YOLO11n yourself?**
   No. `models/yolo11n.pt` uses pretrained Ultralytics COCO weights; no custom training is claimed.
3. **Why is tiled inference needed?**
   Resizing a large image to `640x640` shrinks small components (like USB drives or batteries). Overlapping tiles preserve pixel detail.
4. **How do you prevent detections from disappearing at tile edges?**
   By using overlapping tiles (`overlap=0.20`) and clamping edge tile coordinates to image boundaries in `generate_tile_coordinates`.
5. **How does adaptive Roboflow inference work?**
   `find_dense_regions` divides the image into a grid, finds cells with `>= 2` coarse detections, pads them, and re-runs Roboflow only on those dense regions.
6. **How are tile coordinates mapped back to the full image?**
   By adding the tile's `(x1, y1)` offset to each crop bounding box and clipping to `[0, width] x [0, height]`.
7. **How does `normalize_bbox` handle different model formats?**
   It converts both `[x1, y1, x2, y2]` and Roboflow's center-based `{x, y, width, height}` into clipped `[x1, y1, x2, y2]`.
8. **How does class-aware IoU merging work?**
   Detections are sorted by confidence; two boxes merge only if they map to compatible classes and `IoU >= iou_threshold`.
9. **Why not boost confidence when both models agree?**
   Because uncalibrated confidence inflation misleads users; instead, `max(conf)` is preserved and `model_agreement=True` is recorded separately.
10. **How do you handle unknown or unsupported objects?**
    They are mapped to `Unknown / Unsupported` (`is_known_ewaste=False`) and assigned `Needs manual verification` rather than given fabricated recycling advice.
11. **What are the four verification statuses?**
    `Verified by multiple models`, `Detected by a single model`, `Low confidence`, and `Needs manual verification`.
12. **How do you prevent Roboflow API key leaks?**
    Keys are loaded from `.env` via `python-dotenv`, `.env` is gitignored, and error messages never echo the key or URL query string.
13. **How does the app handle Roboflow timeouts or rate limits (HTTP 429)?**
    `roboflow_infer` enforces a `timeout`, catches `requests.Timeout`, handles `401/403/429`, and returns a warning so YOLO11n results still display.
14. **What image validation checks run before inference?**
    `validate_image_bytes` checks non-empty bytes, `<= 20 MB`, allowed formats (`JPEG`, `PNG`, `WEBP`, `BMP`), PIL `verify()`, and `32..8192 px` dimensions.
15. **What bug did testing catch in `DetectionService`?**
    PIL lazy-loads images inside `with Image.open(...)`, so closing the context before `draw_detections` caused `AssertionError: assert self.fp is not None`; calling `img.load()` and `.copy()` fixed it.
16. **How is SQLite structured?**
    Two tables—`detection_sessions` and `detections`—linked by `session_id` with `ON DELETE CASCADE` and indexes on timestamp, session ID, and category.
17. **How do you prevent SQL injection?**
    All queries in `HistoryRepository` use parameterized `?` placeholders.
18. **Why is uploaded image retention disabled by default?**
    To avoid unnecessary disk growth and privacy exposure (`RETAIN_UPLOADED_IMAGES=false`).
19. **How do you avoid reloading YOLO11n on every Streamlit rerun?**
    Using `@st.cache_resource` on `get_cached_yolo_model`.
20. **How do you test the pipeline offline in CI?**
    By mocking `run_yolo_full_inference`, `run_yolo_tiled_inference`, `roboflow_infer`, and `requests.post` with `unittest.mock.patch`.
21. **Can the app claim device condition or carbon savings?**
    No—visual detection cannot assess internal battery health or physical damage, and carbon savings are not invented without real weight/lifecycle data.
22. **What happens if `models/yolo11n.pt` is missing?**
    `load_yolo_model` raises `ModelLoadError`, which the sidebar displays clearly instead of silently substituting another model.
23. **How is Python 3.10+ compatibility maintained?**
    Using `from __future__ import annotations` and `datetime.now(timezone.utc)` (avoiding Python 3.11-only `datetime.UTC`).
24. **Why separate `DetectionService` from `app.py`?**
    So business logic (validation, detection, annotation, DB persistence) can be unit-tested independently of Streamlit's UI runtime.
25. **What would you add next with a labeled dataset?**
    Quantitative mAP/precision/recall evaluation and fine-tuning an open-weight YOLO model on e-waste classes to reduce cloud API dependency.

---

## G. Pretrained Model Usage vs. Custom Model Training

- **Pretrained Model Usage (this repo's YOLO11n):** Uses `models/yolo11n.pt` trained by Ultralytics on COCO (80 general classes) for zero-shot detection of common electronics (`laptop`, `cell phone`, `keyboard`, `mouse`, `tv`). No training loop or dataset is executed here.
- **Custom Model Training:** Involves curating a labeled dataset, training/fine-tuning weights over epochs, and evaluating mAP on a held-out test split. Here, specialized e-waste detection is provided via the hosted Roboflow model (`e-waste-dataset-r0ojc/43`).
