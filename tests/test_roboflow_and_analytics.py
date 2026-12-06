"""Tests for Roboflow error handling and analytics computations."""

from unittest.mock import MagicMock, patch

import pytest
import requests
from PIL import Image

from src.ewaste_vision.analytics import (
    build_history_trend_chart,
    compute_detection_summary,
    compute_model_comparison,
)
from src.ewaste_vision.detection.roboflow_detector import RoboflowAPIError, roboflow_infer


def test_roboflow_missing_key_raises() -> None:
    img = Image.new("RGB", (64, 64))
    with pytest.raises(RoboflowAPIError, match="not configured"):
        roboflow_infer(img, api_key="")


@pytest.mark.parametrize("status_code,expected", [(401, "authentication"), (429, "rate limit")])
def test_roboflow_http_errors_never_leak_key(status_code: int, expected: str) -> None:
    img = Image.new("RGB", (64, 64))
    secret = "rf_super_secret_token_12345"
    mock_resp = MagicMock(status_code=status_code)
    with (
        patch("src.ewaste_vision.detection.roboflow_detector.requests.post", return_value=mock_resp),
        pytest.raises(RoboflowAPIError) as exc_info,
    ):
        roboflow_infer(img, api_key=secret)
    assert expected in str(exc_info.value).lower()
    assert secret not in str(exc_info.value)


def test_roboflow_timeout_handled() -> None:
    img = Image.new("RGB", (64, 64))
    with (
        patch(
            "src.ewaste_vision.detection.roboflow_detector.requests.post",
            side_effect=requests.Timeout("timed out"),
        ),
        pytest.raises(RoboflowAPIError, match="timed out"),
    ):
        roboflow_infer(img, api_key="dummy-key", timeout=5)


def test_analytics_summary_comparison_and_trend_chart() -> None:
    dets = [
        {
            "ewaste_name": "Laptop",
            "category": "Computing Device",
            "confidence": 0.85,
            "model_agreement": True,
            "is_known_ewaste": True,
            "sources": ["YOLO11n", "Roboflow"],
            "verification_status": "Verified by multiple models",
        },
        {
            "ewaste_name": "Battery",
            "category": "Power Component",
            "confidence": 0.30,
            "model_agreement": False,
            "is_known_ewaste": True,
            "sources": ["Roboflow"],
            "verification_status": "Low confidence",
        },
    ]
    summary = compute_detection_summary(dets)
    assert summary["total_objects"] == 2
    assert summary["battery_device_count"] == 2
    assert summary["storage_device_count"] == 1
    assert summary["multi_model_agreement_count"] == 1

    comp = compute_model_comparison(
        [{"raw_class": "laptop", "confidence": 0.8, "bbox": [0, 0, 100, 100]}],
        [{"raw_class": "notebook", "confidence": 0.85, "bbox": [5, 5, 100, 100]}],
    )
    assert comp["shared_count"] == 1

    fig = build_history_trend_chart(
        [{"session_id": "abc", "created_at": "2026-12-06", "object_count": 2, "image_filename": "a.jpg"}]
    )
    assert len(fig.data) == 1
