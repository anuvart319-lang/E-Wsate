# Technical Documentation

## 1. System Design

E-Waste Vision AI combines a local general-purpose object detector (**YOLO11n**) with a cloud-hosted specialized e-waste detector (**Roboflow Serverless**) to handle both common consumer electronics and dense or specialized e-waste scenes.

## 2. Detection & Post-Processing Algorithms

- **Full-Image Inference:** `run_yolo_full_inference` and `roboflow_infer` establish baseline scene-level detections.
- **Tiled Inference (`tiled_inference.py`):** `get_smart_yolo_tile_settings` selects tile dimensions and overlap dynamically based on image resolution, while `generate_tile_coordinates` guarantees edge coverage. Tile detections are translated back to global image coordinates and clipped to `[0, width] x [0, height]`.
- **Adaptive Dense-Region Inference (`adaptive_inference.py`):** `find_dense_regions` partitions the image into a grid, identifies cells with `>= 2` coarse Roboflow detections, pads those regions, and re-runs Roboflow inference at higher effective resolution.
- **Class-Aware IoU Merging (`detection_merger.py`):**
  - Detections are sorted by descending confidence.
  - Two detections are merged only if they map to compatible canonical e-waste classes (or identical raw classes when unknown) and their `calculate_iou(b1, b2) >= iou_threshold`.
  - Merging keeps the higher-confidence bounding box and `max(conf_a, conf_b)` without artificially inflating confidence.
- **Verification (`verification.py`):** Records `model_agreement` when both YOLO and Roboflow families detect the same object and assigns one of four transparent statuses: `Verified by multiple models`, `Detected by a single model`, `Low confidence`, or `Needs manual verification`.

## 3. Classification & Recommendation Engine

- `CLASS_MAPPING` maps 40 raw label variants to 28 canonical device entries in `EWASTE_DATABASE`.
- Unmapped classes are preserved as `Unknown / Unsupported` (`is_known_ewaste = False`) and flagged for manual verification.
- `generate_recommendation` attaches battery-handling warnings and data-erasure reminders where applicable, alongside an explicit disclaimer that visual detection cannot determine internal device health.

## 4. Analytics & Reporting

- `analytics/statistics.py` computes counts, confidence buckets, battery/storage device counts, and raw YOLO vs. Roboflow overlap statistics.
- `reporting/csv_report.py` and `reporting/pdf_report.py` produce standardized CSV and A4 PDF reports.
