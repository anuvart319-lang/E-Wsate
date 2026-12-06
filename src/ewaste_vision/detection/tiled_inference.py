"""Smart tiled inference for YOLO11n to improve small-object recall."""

from __future__ import annotations

from typing import Any

from PIL import Image

from src.ewaste_vision.detection.yolo_detector import run_yolo_full_inference
from src.ewaste_vision.utils.bbox_utils import normalize_bbox
from src.ewaste_vision.utils.image_utils import ensure_rgb, generate_tile_coordinates


def get_smart_yolo_tile_settings(
    image: Image.Image,
    default_tile_size: int = 640,
    default_overlap: float = 0.20,
) -> tuple[int, float]:
    """Choose tile size and overlap dynamically based on image dimensions."""
    w, h = image.size
    max_dim = max(w, h)
    if max_dim <= 640:
        return (max_dim, 0.0)
    if max_dim <= 1280:
        return (min(default_tile_size, 640), default_overlap)
    return (default_tile_size, max(default_overlap, 0.25))


def run_yolo_tiled_inference(
    image: Image.Image,
    model: Any,
    confidence: float = 0.15,
    tile_size: int = 640,
    overlap: float = 0.20,
    imgsz: int = 640,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run YOLO11n across overlapping image tiles and map boxes back to global coordinates."""
    if model is None:
        return []

    rgb = ensure_rgb(image)
    width, height = rgb.size
    coords = generate_tile_coordinates(width, height, tile_size=tile_size, overlap=overlap)

    if len(coords) <= 1:
        return []

    tiled_detections: list[dict[str, Any]] = []
    for x1, y1, x2, y2 in coords:
        crop = rgb.crop((x1, y1, x2, y2))
        crop_dets = run_yolo_full_inference(
            image=crop,
            model=model,
            confidence=confidence,
            imgsz=imgsz,
            device=device,
        )
        for det in crop_dets:
            bx1, by1, bx2, by2 = det["bbox"]
            global_bbox = normalize_bbox(
                [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1],
                img_width=width,
                img_height=height,
            )
            tiled_detections.append(
                {
                    "raw_class": det["raw_class"],
                    "confidence": det["confidence"],
                    "bbox": global_bbox,
                    "source": "YOLO11n-Tiled",
                    "sources": ["YOLO11n-Tiled"],
                }
            )
    return tiled_detections
