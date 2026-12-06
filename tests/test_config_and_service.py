"""Tests for configuration loading and DetectionService orchestration."""

import io
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from config.settings import Settings, get_settings
from src.ewaste_vision.detection.detection_pipeline import PipelineResult
from src.ewaste_vision.services import DetectionService


def _png_bytes(w: int = 128, h: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=(40, 140, 80)).save(buf, format="PNG")
    return buf.getvalue()


def test_get_settings_env_override(monkeypatch) -> None:
    monkeypatch.setenv("CONFIDENCE_THRESHOLD", "0.35")
    monkeypatch.setenv("RETAIN_UPLOADED_IMAGES", "true")
    s = get_settings()
    assert s.confidence_threshold == 0.35
    assert s.retain_uploaded_images is True


def test_detection_service_valid_and_invalid(tmp_path: Path) -> None:
    settings = Settings(
        database_path=tmp_path / "test.db",
        outputs_dir=tmp_path / "outputs",
        reports_dir=tmp_path / "outputs" / "reports",
        detections_dir=tmp_path / "outputs" / "detections",
        retain_uploaded_images=False,
    )
    service = DetectionService(settings=settings)

    bad_resp = service.process_image_bytes(b"corrupt", "bad.png", yolo_model=None)
    assert bad_resp.error_message is not None
    assert bad_resp.session_id is None

    mock_res = PipelineResult(
        detections=[
            {
                "object_id": 1,
                "raw_class": "laptop",
                "ewaste_name": "Laptop",
                "is_known_ewaste": True,
                "confidence": 0.9,
                "bbox": [10, 10, 100, 100],
                "source": "YOLO11n",
                "sources": ["YOLO11n"],
                "model_agreement": False,
                "verification_status": "Detected by a single model",
                "category": "Computing Device",
                "materials": "Aluminium",
                "handling_concern": "Battery",
                "recommended_action": "Data wipe",
                "reuse_guidance": "Check battery",
                "disposal_guidance": "Do not trash",
            }
        ]
    )
    with patch(
        "src.ewaste_vision.services.detection_service.run_detection_pipeline",
        return_value=mock_res,
    ):
        ok_resp = service.process_image_bytes(_png_bytes(), "laptop.png", yolo_model=object())

    assert ok_resp.error_message is None
    assert ok_resp.session_id is not None
    assert ok_resp.annotated_image is not None
    assert not list((tmp_path / "outputs" / "detections").iterdir())
