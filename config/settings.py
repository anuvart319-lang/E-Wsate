"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _get_bool(key: str, default: bool = False) -> bool:
    val = os.environ.get(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _get_float(key: str, default: float) -> float:
    val = os.environ.get(key)
    if val is None or not val.strip():
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _get_int(key: str, default: int) -> int:
    val = os.environ.get(key)
    if val is None or not val.strip():
        return default
    try:
        return int(val)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Centralized runtime settings for E-Waste Vision AI."""

    app_name: str = "E-Waste Vision AI"
    app_version: str = "2.0.0"

    # Model & API configuration
    roboflow_api_key: str = ""
    roboflow_model_id: str = "e-waste-dataset-r0ojc/43"
    roboflow_api_url: str = "https://serverless.roboflow.com"
    roboflow_timeout: int = 30
    yolo_model_path: Path = BASE_DIR / "models" / "yolo11n.pt"

    # Detection defaults
    confidence_threshold: float = 0.20
    yolo_confidence_threshold: float = 0.15
    roboflow_confidence_threshold: float = 0.20
    iou_threshold: float = 0.45
    yolo_imgsz: int = 640
    tile_size: int = 640
    tile_overlap: float = 0.20

    # Storage & outputs
    database_path: Path = BASE_DIR / "data" / "ewaste_history.db"
    outputs_dir: Path = BASE_DIR / "outputs"
    reports_dir: Path = BASE_DIR / "outputs" / "reports"
    detections_dir: Path = BASE_DIR / "outputs" / "detections"
    retain_uploaded_images: bool = False

    # Image validation limits
    max_image_size_mb: float = 20.0
    min_image_dimension: int = 32
    max_image_dimension: int = 8192

    # Logging
    log_level: str = "INFO"

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.detections_dir.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    """Build a Settings instance from the current environment."""
    return Settings(
        roboflow_api_key=os.environ.get("ROBOFLOW_API_KEY", "").strip(),
        roboflow_model_id=os.environ.get(
            "ROBOFLOW_MODEL_ID", "e-waste-dataset-r0ojc/43"
        ).strip(),
        roboflow_timeout=_get_int("ROBOFLOW_TIMEOUT", 30),
        yolo_model_path=Path(
            os.environ.get("YOLO_MODEL_PATH", str(BASE_DIR / "models" / "yolo11n.pt"))
        ),
        confidence_threshold=_get_float("CONFIDENCE_THRESHOLD", 0.20),
        yolo_confidence_threshold=_get_float("YOLO_CONFIDENCE_THRESHOLD", 0.15),
        roboflow_confidence_threshold=_get_float("ROBOFLOW_CONFIDENCE_THRESHOLD", 0.20),
        iou_threshold=_get_float("IOU_THRESHOLD", 0.45),
        yolo_imgsz=_get_int("YOLO_IMGSZ", 640),
        tile_size=_get_int("TILE_SIZE", 640),
        tile_overlap=_get_float("TILE_OVERLAP", 0.20),
        database_path=Path(
            os.environ.get("DATABASE_PATH", str(BASE_DIR / "data" / "ewaste_history.db"))
        ),
        retain_uploaded_images=_get_bool("RETAIN_UPLOADED_IMAGES", False),
        log_level=os.environ.get("LOG_LEVEL", "INFO").strip().upper(),
    )
