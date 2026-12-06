"""Class-aware IoU detection merging and source normalization."""

from __future__ import annotations

from typing import Any

from src.ewaste_vision.classification.ewaste_classifier import map_to_ewaste_name
from src.ewaste_vision.utils.bbox_utils import calculate_iou, normalize_bbox


def canonical_source_name(source: str) -> str:
    """Normalize a detection source name into a canonical label."""
    s = str(source).strip().lower()
    if "yolo" in s and "tile" in s:
        return "YOLO11n-Tiled"
    if "yolo" in s:
        return "YOLO11n"
    if "roboflow" in s and ("adapt" in s or "tile" in s or "dense" in s):
        return "Roboflow-Adaptive"
    if "roboflow" in s:
        return "Roboflow"
    return str(source).strip() or "Unknown"


def clean_sources(sources: Any) -> list[str]:
    """Flatten, canonicalize, and deduplicate a list of detection sources."""
    if sources is None:
        return []
    if isinstance(sources, str):
        items = [sources]
    elif isinstance(sources, (list, tuple, set)):
        items = list(sources)
    else:
        items = [str(sources)]

    seen: set[str] = set()
    cleaned: list[str] = []
    for item in items:
        canon = canonical_source_name(str(item))
        if canon not in seen:
            seen.add(canon)
            cleaned.append(canon)
    return cleaned


def _model_family(source: str) -> str:
    s = source.lower()
    if "yolo" in s:
        return "YOLO"
    if "roboflow" in s:
        return "Roboflow"
    return source


def _compatible_classes(det_a: dict[str, Any], det_b: dict[str, Any]) -> bool:
    name_a, known_a = map_to_ewaste_name(det_a.get("raw_class", ""))
    name_b, known_b = map_to_ewaste_name(det_b.get("raw_class", ""))
    if known_a and known_b:
        return name_a == name_b
    return str(det_a.get("raw_class", "")).strip().lower() == str(
        det_b.get("raw_class", "")
    ).strip().lower()


def merge_two_detections(primary: dict[str, Any], secondary: dict[str, Any]) -> dict[str, Any]:
    """Merge two overlapping detections, keeping higher-confidence geometry without inflating confidence."""
    p_conf = float(primary.get("confidence", 0.0))
    s_conf = float(secondary.get("confidence", 0.0))
    winner, other = (primary, secondary) if p_conf >= s_conf else (secondary, primary)

    merged_sources = clean_sources(
        list(winner.get("sources") or [winner.get("source", "")])
        + list(other.get("sources") or [other.get("source", "")])
    )
    families = {_model_family(s) for s in merged_sources}

    merged = dict(winner)
    merged["confidence"] = max(p_conf, s_conf)
    merged["sources"] = merged_sources
    merged["source"] = " + ".join(merged_sources) if merged_sources else winner.get("source", "")
    merged["model_agreement"] = len(families) >= 2
    return merged


def merge_class_aware_detections(
    detections: list[dict[str, Any]],
    iou_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Merge duplicate/overlapping detections of compatible classes using class-aware IoU."""
    if not detections:
        return []

    normalized_dets: list[dict[str, Any]] = []
    for det in detections:
        item = dict(det)
        item["bbox"] = normalize_bbox(det["bbox"])
        item["confidence"] = float(det.get("confidence", 0.0))
        srcs = clean_sources(det.get("sources") or [det.get("source", "")])
        item["sources"] = srcs
        item["source"] = " + ".join(srcs) if srcs else str(det.get("source", ""))
        normalized_dets.append(item)

    normalized_dets.sort(key=lambda d: d["confidence"], reverse=True)

    merged_results: list[dict[str, Any]] = []
    for candidate in normalized_dets:
        matched_idx: int | None = None
        best_iou = 0.0
        for idx, existing in enumerate(merged_results):
            if not _compatible_classes(candidate, existing):
                continue
            iou = calculate_iou(candidate["bbox"], existing["bbox"])
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                matched_idx = idx

        if matched_idx is None:
            families = {_model_family(s) for s in candidate["sources"]}
            candidate["model_agreement"] = len(families) >= 2
            merged_results.append(candidate)
        else:
            merged_results[matched_idx] = merge_two_detections(
                merged_results[matched_idx], candidate
            )

    return merged_results
