# Detection Pipeline Guide

```mermaid
flowchart TD
    IMG["Input Image"] --> VAL["Image Validation"]
    VAL --> YF["YOLO11n Full Inference"]
    VAL --> YT["YOLO11n Tiled Inference"]
    VAL --> RFF["Roboflow Full Inference"]
    RFF --> DENSE["Dense Region Detection"]
    DENSE --> RFA["Roboflow Adaptive Tiled Inference"]
    YF --> NORM["BBox & Source Normalization"]
    YT --> NORM
    RFF --> NORM
    RFA --> NORM
    NORM --> MERGE["Class-Aware IoU Merging"]
    MERGE --> VER["Verification & Classification"]
    VER --> OUT["Annotated Image, Analytics, History & Reports"]
```

## Step-by-Step Execution

1. **Input Validation (`validate_image_bytes`):** Verifies non-empty bytes, size `<= 20 MB`, supported format (`JPEG`, `JPG`, `PNG`, `WEBP`, `BMP`), valid image decoding, and dimensions within `32..8192 px`.
2. **YOLO11n Full Inference:** Runs `model.predict()` on the RGB image at `yolo_confidence` and `yolo_imgsz`.
3. **YOLO11n Tiled Inference:** Computes overlapping tiles via `get_smart_yolo_tile_settings` and `generate_tile_coordinates`, runs YOLO on each crop, and maps coordinates back to the full image.
4. **Roboflow Full Inference:** Encodes the image as JPEG base64 and posts to `https://serverless.roboflow.com/e-waste-dataset-r0ojc/43`.
5. **Roboflow Adaptive Inference:** Calls `find_dense_regions` on coarse Roboflow detections (or tiles large images) and re-runs Roboflow on cropped dense regions (capped at `max_tiles=6`).
6. **Class-Aware IoU Merging:** Normalizes bounding boxes and source labels, sorts by confidence, and merges compatible overlapping boxes where `IoU >= iou_threshold`.
7. **Confidence Filtering & Verification:** Filters merged detections by `final_confidence`, maps classes to `EWASTE_DATABASE` (or `Unknown / Unsupported`), assigns `object_id`, and sets `verification_status`.
8. **Output Generation:** Renders bounding boxes (`draw_detections`), persists session/detection rows to SQLite, and prepares analytics and CSV/PDF reports.
