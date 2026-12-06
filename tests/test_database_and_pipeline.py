"""Tests for SQLite history repository and mocked detection pipeline."""

from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src.ewaste_vision.database import HistoryRepository
from src.ewaste_vision.detection import PipelineConfig, run_detection_pipeline


def test_sqlite_history_crud(tmp_path: Path) -> None:
    repo = HistoryRepository(tmp_path / "history.db")
    sid = repo.save_session(
        image_filename="desk.jpg",
        detections=[
            {
                "object_id": 1,
                "raw_class": "laptop",
                "ewaste_name": "Laptop",
                "category": "Computing Device",
                "confidence": 0.91,
                "verification_status": "Verified by multiple models",
                "model_agreement": True,
                "sources": ["YOLO11n", "Roboflow"],
                "bbox": [10, 10, 200, 200],
            }
        ],
        image_width=640,
        image_height=480,
    )
    sessions = repo.list_sessions(search_query="desk", category_filter="Computing Device")
    assert len(sessions) == 1
    assert sessions[0]["session_id"] == sid

    details = repo.get_session_details(sid)
    assert details is not None
    assert len(details["detections"]) == 1
    assert details["detections"][0]["ewaste_name"] == "Laptop"

    assert repo.delete_session(sid) is True
    assert repo.get_session_details(sid) is None


def test_mocked_detection_pipeline() -> None:
    img = Image.new("RGB", (640, 480), color=(255, 255, 255))
    mock_yolo = [
        {"raw_class": "cell phone", "confidence": 0.80, "bbox": [50, 50, 150, 150], "source": "YOLO11n", "sources": ["YOLO11n"]}
    ]
    mock_rf = [
        {"raw_class": "mobile phone", "confidence": 0.86, "bbox": [52, 52, 152, 152], "source": "Roboflow", "sources": ["Roboflow"]}
    ]
    with (
        patch("src.ewaste_vision.detection.detection_pipeline.run_yolo_full_inference", return_value=mock_yolo),
        patch("src.ewaste_vision.detection.detection_pipeline.run_yolo_tiled_inference", return_value=[]),
        patch("src.ewaste_vision.detection.detection_pipeline.roboflow_infer", return_value=mock_rf),
        patch("src.ewaste_vision.detection.detection_pipeline.run_adaptive_roboflow_inference", return_value=[]),
    ):
        res = run_detection_pipeline(
            image=img,
            yolo_model=object(),
            api_key="dummy-test-key",
            config=PipelineConfig(),
        )
    assert len(res.detections) == 1
    assert res.detections[0]["ewaste_name"] == "Mobile Phone"
    assert res.detections[0]["verification_status"] == "Verified by multiple models"
