"""Coarse-to-fine adaptive dense-region inference for Roboflow."""

from __future__ import annotations

from typing import Any

from PIL import Image

from src.ewaste_vision.detection.roboflow_detector import roboflow_infer
from src.ewaste_vision.utils.bbox_utils import normalize_bbox
from src.ewaste_vision.utils.image_utils import ensure_rgb, generate_tile_coordinates


def find_dense_regions(
    detections: list[dict[str, Any]],
    img_width: int,
    img_height: int,
    grid_rows: int = 2,
    grid_cols: int = 2,
    min_detections_per_region: int = 2,
    padding_ratio: float = 0.10,
) -> list[tuple[int, int, int, int]]:
    """Identify image regions with dense coarse detections for fine-grained re-scanning."""
    if not detections:
        return []

    cell_w = img_width / max(1, grid_cols)
    cell_h = img_height / max(1, grid_rows)
    counts: dict[tuple[int, int], int] = {}

    for det in detections:
        x1, y1, x2, y2 = normalize_bbox(det["bbox"], img_width=img_width, img_height=img_height)
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        col = min(grid_cols - 1, max(0, int(cx / cell_w)))
        row = min(grid_rows - 1, max(0, int(cy / cell_h)))
        counts[(row, col)] = counts.get((row, col), 0) + 1

    pad_x = int(cell_w * padding_ratio)
    pad_y = int(cell_h * padding_ratio)

    regions: list[tuple[int, int, int, int]] = []
    for (row, col), count in counts.items():
        if count >= min_detections_per_region:
            rx1 = max(0, int(col * cell_w) - pad_x)
            ry1 = max(0, int(row * cell_h) - pad_y)
            rx2 = min(img_width, int((col + 1) * cell_w) + pad_x)
            ry2 = min(img_height, int((row + 1) * cell_h) + pad_y)
            regions.append((rx1, ry1, rx2, ry2))
    return regions


def run_adaptive_roboflow_inference(
    image: Image.Image,
    coarse_detections: list[dict[str, Any]],
    api_key: str,
    model_id: str = "e-waste-dataset-r0ojc/43",
    confidence: float = 0.20,
    tile_size: int = 640,
    overlap: float = 0.20,
    timeout: int = 30,
    max_tiles: int = 6,
) -> list[dict[str, Any]]:
    """Run fine-grained Roboflow inference on dense regions or large images."""
    rgb = ensure_rgb(image)
    width, height = rgb.size

    regions = find_dense_regions(coarse_detections, width, height)
    if not regions and max(width, height) > tile_size:
        regions = generate_tile_coordinates(width, height, tile_size=tile_size, overlap=overlap)

    if not regions:
        return []

    adaptive_detections: list[dict[str, Any]] = []
    for x1, y1, x2, y2 in regions[:max_tiles]:
        if (x2 - x1) < 64 or (y2 - y1) < 64:
            continue
        crop = rgb.crop((x1, y1, x2, y2))
        crop_dets = roboflow_infer(
            image=crop,
            api_key=api_key,
            model_id=model_id,
            confidence=confidence,
            timeout=timeout,
            source_label="Roboflow-Adaptive",
        )
        for det in crop_dets:
            bx1, by1, bx2, by2 = det["bbox"]
            global_bbox = normalize_bbox(
                [bx1 + x1, by1 + y1, bx2 + x1, by2 + y1],
                img_width=width,
                img_height=height,
            )
            adaptive_detections.append(
                {
                    "raw_class": det["raw_class"],
                    "confidence": det["confidence"],
                    "bbox": global_bbox,
                    "source": "Roboflow-Adaptive",
                    "sources": ["Roboflow-Adaptive"],
                }
            )
    return adaptive_detections
