"""Rule-based e-waste reuse, repair, recycling, and safety recommendation engine."""

from __future__ import annotations

from typing import Any

from src.ewaste_vision.recommendations.ewaste_database import get_ewaste_info

BATTERY_DEVICES = {
    "Laptop",
    "Mobile Phone",
    "Smartphone",
    "Tablet",
    "Battery",
    "Calculator",
}

STORAGE_DEVICES = {
    "Laptop",
    "Desktop Computer",
    "Mobile Phone",
    "Smartphone",
    "Tablet",
    "HDD",
    "SSD",
    "USB Flash Drive",
    "Memory Card",
}

HIGH_HAZARD_DEVICES = {"Battery", "CRT TV", "Power Supply"}


def generate_recommendation(detection: dict[str, Any]) -> dict[str, Any]:
    """Generate preliminary handling, reuse, repair, and safety guidance for a detection."""
    ewaste_name = detection.get("ewaste_name", "Unknown / Unsupported")
    is_known = bool(detection.get("is_known_ewaste", ewaste_name != "Unknown / Unsupported"))
    info = get_ewaste_info(ewaste_name) if is_known else get_ewaste_info("Unknown / Unsupported")

    warnings: list[str] = []
    if not is_known:
        warnings.append(
            "Object could not be mapped to a supported e-waste category. Manual inspection required."
        )
    if ewaste_name in BATTERY_DEVICES:
        warnings.append(
            "Battery handling warning: Inspect for swelling or damage; keep away from heat and do not puncture."
        )
    if ewaste_name in STORAGE_DEVICES:
        warnings.append(
            "Data removal reminder: Back up and securely erase all personal or sensitive data before transfer or recycling."
        )
    if ewaste_name in HIGH_HAZARD_DEVICES:
        warnings.append(
            "Specialized handling required: Do not dismantle casually or place in general waste."
        )

    return {
        "object_id": detection.get("object_id"),
        "device": ewaste_name,
        "raw_class": detection.get("raw_class", ""),
        "category": info["category"],
        "is_known_ewaste": is_known,
        "reuse_recommendation": info["reuse_guidance"],
        "repair_recommendation": (
            "Evaluate functional condition physically before attempting repair or refurbishment."
            if is_known
            else "Manual identification required before repair assessment."
        ),
        "recycling_recommendation": info["recommended_action"],
        "disposal_guidance": info["disposal_guidance"],
        "safety_warnings": warnings,
        "disclaimer": (
            "Preliminary guidance based on visual class detection only; physical inspection is "
            "required to determine actual device condition."
        ),
    }


def generate_batch_recommendations(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate recommendations for a list of detections."""
    return [generate_recommendation(det) for det in detections]
