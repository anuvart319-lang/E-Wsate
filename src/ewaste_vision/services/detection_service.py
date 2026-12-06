"""Application service orchestrating validation, detection, annotation, and history."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from config.settings import Settings
from src.ewaste_vision.database.history_repository import HistoryRepository
from src.ewaste_vision.detection.detection_pipeline import (
    PipelineConfig,
    PipelineResult,
    run_detection_pipeline,
)
from src.ewaste_vision.utils.image_utils import draw_detections, ensure_rgb
from src.ewaste_vision.utils.validators import ImageValidationResult, validate_image_bytes


@dataclass
class DetectionResponse:
    """Complete result returned to the UI for a single image analysis."""

    session_id: str | None = None
    filename: str = ""
    validation: ImageValidationResult | None = None
    pipeline_result: PipelineResult = field(default_factory=PipelineResult)
    annotated_image: Image.Image | None = None
    error_message: str | None = None


class DetectionService:
    """High-level service coordinating detection, annotation, and SQLite persistence."""

    def __init__(self, settings: Settings, repository: HistoryRepository | None = None) -> None:
        self.settings = settings
        self.settings.ensure_directories()
        self.repository = repository or HistoryRepository(settings.database_path)

    def process_image_bytes(
        self,
        image_bytes: bytes,
        filename: str,
        yolo_model: Any,
        pipeline_config: PipelineConfig | None = None,
        save_to_history: bool = True,
        retain_image: bool | None = None,
    ) -> DetectionResponse:
        """Validate, detect, annotate, and optionally persist an image analysis session."""
        validation = validate_image_bytes(
            image_bytes,
            filename=filename,
            max_size_mb=self.settings.max_image_size_mb,
            min_dim=self.settings.min_image_dimension,
            max_dim=self.settings.max_image_dimension,
        )
        if not validation.is_valid:
            return DetectionResponse(
                filename=filename,
                validation=validation,
                error_message=validation.error_message,
            )

        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            rgb_image = ensure_rgb(img).copy()

        result = run_detection_pipeline(
            image=rgb_image,
            yolo_model=yolo_model,
            api_key=self.settings.roboflow_api_key,
            config=pipeline_config,
        )
        annotated = draw_detections(rgb_image, result.detections)

        should_retain = (
            self.settings.retain_uploaded_images if retain_image is None else retain_image
        )
        retained_path: str | None = None
        if should_retain:
            safe_name = Path(filename).name or "upload.png"
            out_path = self.settings.detections_dir / safe_name
            annotated.save(out_path)
            retained_path = str(out_path)

        session_id: str | None = None
        if save_to_history:
            session_id = self.repository.save_session(
                image_filename=filename,
                detections=result.detections,
                image_width=validation.width,
                image_height=validation.height,
                retained_image_path=retained_path,
            )

        return DetectionResponse(
            session_id=session_id,
            filename=filename,
            validation=validation,
            pipeline_result=result,
            annotated_image=annotated,
        )
