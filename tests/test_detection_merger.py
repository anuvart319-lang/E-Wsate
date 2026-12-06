"""Tests for class-aware IoU detection merging and duplicate removal."""

import pytest

from src.ewaste_vision.detection.detection_merger import (
    clean_sources,
    merge_class_aware_detections,
)


def test_clean_sources_deduplicates_and_canonicalizes() -> None:
    cleaned = clean_sources(["yolo11n", "YOLO11n-Tiled", "yolo", "Roboflow-Adaptive"])
    assert cleaned == ["YOLO11n", "YOLO11n-Tiled", "Roboflow-Adaptive"]


def test_merge_compatible_overlapping_detections_preserves_confidence() -> None:
    dets = [
        {"raw_class": "cell phone", "confidence": 0.72, "bbox": [10, 10, 110, 110], "source": "YOLO11n"},
        {"raw_class": "mobile phone", "confidence": 0.81, "bbox": [12, 12, 112, 112], "source": "Roboflow"},
    ]
    merged = merge_class_aware_detections(dets, iou_threshold=0.45)
    assert len(merged) == 1
    assert merged[0]["confidence"] == pytest.approx(0.81)  # Never inflated above max
    assert merged[0]["model_agreement"] is True
    assert set(merged[0]["sources"]) == {"YOLO11n", "Roboflow"}


def test_merge_keeps_different_classes_separate() -> None:
    dets = [
        {"raw_class": "laptop", "confidence": 0.85, "bbox": [10, 10, 110, 110], "source": "YOLO11n"},
        {"raw_class": "keyboard", "confidence": 0.70, "bbox": [12, 12, 112, 112], "source": "Roboflow"},
    ]
    merged = merge_class_aware_detections(dets, iou_threshold=0.45)
    assert len(merged) == 2
