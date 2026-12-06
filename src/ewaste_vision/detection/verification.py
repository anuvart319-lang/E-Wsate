"""Multi-model verification and e-waste metadata enrichment."""

from __future__ import annotations

from typing import Any

from src.ewaste_vision.classification.ewaste_classifier import map_to_ewaste_name
from src.ewaste_vision.detection.detection_merger import clean_sources
from src.ewaste_vision.recommendations.ewaste_database import get_ewaste_info


def determine_verification_status(
    confidence: float,
    model_agreement: bool,
    is_known_ewaste: bool,
    low_confidence_threshold: float = 0.35,
    manual_review_threshold: float = 0.20,
) -> str:
    """Assign a transparent verification status without inflating model confidence."""
    if not is_known_ewaste:
        return "Needs manual verification"
    if confidence < manual_review_threshold:
        return "Needs manual verification"
    if model_agreement:
        return "Verified by multiple models"
    if confidence < low_confidence_threshold:
        return "Low confidence"
    return "Detected by a single model"


def apply_verification(
    detections: list[dict[str, Any]],
    low_confidence_threshold: float = 0.35,
    manual_review_threshold: float = 0.20,
) -> list[dict[str, Any]]:
    """Enrich merged detections with stable IDs, e-waste info, and verification status."""
    enriched: list[dict[str, Any]] = []
    for idx, det in enumerate(detections, start=1):
        raw_class = str(det.get("raw_class", "")).strip()
        ewaste_name, is_known = map_to_ewaste_name(raw_class)
        info = get_ewaste_info(ewaste_name) if is_known else get_ewaste_info("Unknown / Unsupported")

        confidence = float(det.get("confidence", 0.0))
        sources = clean_sources(det.get("sources") or [det.get("source", "")])
        families = {
            "YOLO" if "yolo" in s.lower() else ("Roboflow" if "roboflow" in s.lower() else s)
            for s in sources
        }
        model_agreement = bool(det.get("model_agreement", len(families) >= 2))

        status = determine_verification_status(
            confidence=confidence,
            model_agreement=model_agreement,
            is_known_ewaste=is_known,
            low_confidence_threshold=low_confidence_threshold,
            manual_review_threshold=manual_review_threshold,
        )

        enriched.append(
            {
                "object_id": idx,
                "raw_class": raw_class,
                "ewaste_name": ewaste_name,
                "is_known_ewaste": is_known,
                "confidence": confidence,
                "bbox": list(det["bbox"]),
                "source": " + ".join(sources) if sources else str(det.get("source", "")),
                "sources": sources,
                "model_agreement": model_agreement,
                "verification_status": status,
                "category": info["category"],
                "materials": info["materials"],
                "handling_concern": info["handling_concern"],
                "recommended_action": info["recommended_action"],
                "reuse_guidance": info["reuse_guidance"],
                "disposal_guidance": info["disposal_guidance"],
            }
        )
    return enriched
