"""Bounding box normalization, clipping, and IoU utilities."""

from __future__ import annotations

from typing import Any


def normalize_bbox(
    bbox: Any,
    img_width: int | None = None,
    img_height: int | None = None,
) -> list[float]:
    """Normalize supported bbox formats into [x1, y1, x2, y2].

    Supports:
    - [x1, y1, x2, y2] (list/tuple)
    - {"x1": ..., "y1": ..., "x2": ..., "y2": ...}
    - {"x": center_x, "y": center_y, "width": w, "height": h} (Roboflow format)
    """
    if isinstance(bbox, dict):
        if all(k in bbox for k in ("x1", "y1", "x2", "y2")):
            x1, y1, x2, y2 = (
                float(bbox["x1"]),
                float(bbox["y1"]),
                float(bbox["x2"]),
                float(bbox["y2"]),
            )
        elif all(k in bbox for k in ("x", "y", "width", "height")):
            cx, cy = float(bbox["x"]), float(bbox["y"])
            w, h = float(bbox["width"]), float(bbox["height"])
            x1, y1 = cx - w / 2.0, cy - h / 2.0
            x2, y2 = cx + w / 2.0, cy + h / 2.0
        else:
            raise ValueError(f"Unsupported bbox dictionary keys: {list(bbox.keys())}")
    elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    else:
        raise ValueError(f"Unsupported bbox format: {bbox!r}")

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    if img_width is not None and img_height is not None:
        return clip_bbox([x1, y1, x2, y2], img_width, img_height)
    return [x1, y1, x2, y2]


def clip_bbox(bbox: list[float], img_width: int, img_height: int) -> list[float]:
    """Clip [x1, y1, x2, y2] coordinates to image boundaries."""
    x1 = max(0.0, min(float(bbox[0]), float(img_width)))
    y1 = max(0.0, min(float(bbox[1]), float(img_height)))
    x2 = max(0.0, min(float(bbox[2]), float(img_width)))
    y2 = max(0.0, min(float(bbox[3]), float(img_height)))
    return [x1, y1, x2, y2]


def bbox_area(bbox: list[float]) -> float:
    """Return the area of an [x1, y1, x2, y2] bounding box."""
    w = max(0.0, float(bbox[2]) - float(bbox[0]))
    h = max(0.0, float(bbox[3]) - float(bbox[1]))
    return w * h


def calculate_iou(box1: Any, box2: Any) -> float:
    """Calculate Intersection over Union (IoU) between two bounding boxes."""
    b1 = normalize_bbox(box1)
    b2 = normalize_bbox(box2)

    inter_x1 = max(b1[0], b2[0])
    inter_y1 = max(b1[1], b2[1])
    inter_x2 = min(b1[2], b2[2])
    inter_y2 = min(b1[3], b2[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area <= 0.0:
        return 0.0

    union_area = bbox_area(b1) + bbox_area(b2) - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area
