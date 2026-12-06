"""Tests for multi-model verification and unknown object handling."""

from src.ewaste_vision.detection.verification import apply_verification


def test_verification_statuses() -> None:
    dets = [
        {
            "raw_class": "laptop",
            "confidence": 0.85,
            "bbox": [0, 0, 50, 50],
            "sources": ["YOLO11n", "Roboflow"],
            "model_agreement": True,
        },
        {
            "raw_class": "mouse",
            "confidence": 0.60,
            "bbox": [60, 60, 100, 100],
            "sources": ["YOLO11n"],
            "model_agreement": False,
        },
        {
            "raw_class": "keyboard",
            "confidence": 0.25,
            "bbox": [10, 60, 50, 100],
            "sources": ["Roboflow"],
            "model_agreement": False,
        },
        {
            "raw_class": "chair",
            "confidence": 0.90,
            "bbox": [120, 120, 200, 200],
            "sources": ["YOLO11n"],
            "model_agreement": False,
        },
    ]
    verified = apply_verification(dets)
    assert verified[0]["verification_status"] == "Verified by multiple models"
    assert verified[0]["object_id"] == 1
    assert verified[1]["verification_status"] == "Detected by a single model"
    assert verified[2]["verification_status"] == "Low confidence"
    assert verified[3]["verification_status"] == "Needs manual verification"
    assert verified[3]["is_known_ewaste"] is False
