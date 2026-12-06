"""Detection analytics, environmental insights, and model comparison statistics."""

from __future__ import annotations

from collections import Counter
from typing import Any

from src.ewaste_vision.classification.ewaste_classifier import map_to_ewaste_name
from src.ewaste_vision.recommendations.recommendation_engine import (
    BATTERY_DEVICES,
    STORAGE_DEVICES,
)
from src.ewaste_vision.utils.bbox_utils import calculate_iou


def compute_detection_summary(
    detections: list[dict[str, Any]],
    high_conf_threshold: float = 0.60,
    low_conf_threshold: float = 0.35,
) -> dict[str, Any]:
    """Compute transparent summary statistics from verified detections."""
    total = len(detections)
    categories = [d.get("category", "Unknown / Unsupported") for d in detections]
    devices = [d.get("ewaste_name", "Unknown / Unsupported") for d in detections]
    confidences = [float(d.get("confidence", 0.0)) for d in detections]

    all_sources: list[str] = []
    for d in detections:
        all_sources.extend(d.get("sources") or [])

    return {
        "total_objects": total,
        "unique_categories": len(set(categories)) if total else 0,
        "unique_devices": len(set(devices)) if total else 0,
        "high_confidence_count": sum(1 for c in confidences if c >= high_conf_threshold),
        "low_confidence_count": sum(1 for c in confidences if c < low_conf_threshold),
        "multi_model_agreement_count": sum(1 for d in detections if d.get("model_agreement")),
        "unknown_object_count": sum(1 for d in detections if not d.get("is_known_ewaste", True)),
        "battery_device_count": sum(1 for d in detections if d.get("ewaste_name") in BATTERY_DEVICES),
        "storage_device_count": sum(1 for d in detections if d.get("ewaste_name") in STORAGE_DEVICES),
        "average_confidence": (sum(confidences) / total) if total else 0.0,
        "category_counts": dict(Counter(categories)),
        "device_counts": dict(Counter(devices)),
        "source_counts": dict(Counter(all_sources)),
        "verification_counts": dict(
            Counter(d.get("verification_status", "Unknown") for d in detections)
        ),
    }


def compute_model_comparison(
    yolo_raw: list[dict[str, Any]],
    roboflow_raw: list[dict[str, Any]],
    iou_threshold: float = 0.45,
) -> dict[str, Any]:
    """Compare raw YOLO11n and Roboflow predictions without claiming ground-truth accuracy."""
    matched_pairs: list[dict[str, Any]] = []
    matched_rf_indices: set[int] = set()

    for y_det in yolo_raw:
        y_name, _ = map_to_ewaste_name(y_det.get("raw_class", ""))
        best_iou = 0.0
        best_rf_idx: int | None = None
        for r_idx, r_det in enumerate(roboflow_raw):
            if r_idx in matched_rf_indices:
                continue
            r_name, _ = map_to_ewaste_name(r_det.get("raw_class", ""))
            if y_name != r_name:
                continue
            iou = calculate_iou(y_det["bbox"], r_det["bbox"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_rf_idx = r_idx

        if best_rf_idx is not None:
            matched_rf_indices.add(best_rf_idx)
            r_det = roboflow_raw[best_rf_idx]
            matched_pairs.append(
                {
                    "device": y_name,
                    "yolo_confidence": float(y_det.get("confidence", 0.0)),
                    "roboflow_confidence": float(r_det.get("confidence", 0.0)),
                    "iou": round(best_iou, 3),
                }
            )

    return {
        "yolo_count": len(yolo_raw),
        "roboflow_count": len(roboflow_raw),
        "shared_count": len(matched_pairs),
        "yolo_only_count": len(yolo_raw) - len(matched_pairs),
        "roboflow_only_count": len(roboflow_raw) - len(matched_rf_indices),
        "matched_pairs": matched_pairs,
    }
