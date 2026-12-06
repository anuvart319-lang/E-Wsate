"""End-to-end dual-model e-waste detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from src.ewaste_vision.detection.adaptive_inference import run_adaptive_roboflow_inference
from src.ewaste_vision.detection.detection_merger import merge_class_aware_detections
from src.ewaste_vision.detection.roboflow_detector import RoboflowAPIError, roboflow_infer
from src.ewaste_vision.detection.tiled_inference import (
    get_smart_yolo_tile_settings,
    run_yolo_tiled_inference,
)
from src.ewaste_vision.detection.verification import apply_verification
from src.ewaste_vision.detection.yolo_detector import run_yolo_full_inference
from src.ewaste_vision.utils.image_utils import ensure_rgb
from src.ewaste_vision.utils.logging_config import get_logger
from src.ewaste_vision.utils.validators import validate_confidence, validate_iou_threshold

logger = get_logger(__name__)


@dataclass
class PipelineConfig:
    """Runtime configuration for a detection pipeline execution."""

    enable_yolo: bool = True
    enable_yolo_tiled: bool = True
    enable_roboflow: bool = True
    enable_roboflow_adaptive: bool = True
    yolo_confidence: float = 0.15
    roboflow_confidence: float = 0.20
    final_confidence: float = 0.20
    iou_threshold: float = 0.45
    yolo_imgsz: int = 640
    tile_size: int = 640
    tile_overlap: float = 0.20
    roboflow_model_id: str = "e-waste-dataset-r0ojc/43"
    roboflow_timeout: int = 30


@dataclass
class PipelineResult:
    """Structured output from running the detection pipeline."""

    detections: list[dict[str, Any]] = field(default_factory=list)
    yolo_raw: list[dict[str, Any]] = field(default_factory=list)
    roboflow_raw: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stage_counts: dict[str, int] = field(default_factory=dict)


def run_detection_pipeline(
    image: Image.Image,
    yolo_model: Any = None,
    api_key: str = "",
    config: PipelineConfig | None = None,
) -> PipelineResult:
    """Execute the full multi-path detection, merging, and verification pipeline."""
    cfg = config or PipelineConfig()
    rgb = ensure_rgb(image)

    yolo_conf = validate_confidence(cfg.yolo_confidence, 0.15)
    rf_conf = validate_confidence(cfg.roboflow_confidence, 0.20)
    final_conf = validate_confidence(cfg.final_confidence, 0.20)
    iou_thresh = validate_iou_threshold(cfg.iou_threshold, 0.45)

    yolo_full: list[dict[str, Any]] = []
    yolo_tiled: list[dict[str, Any]] = []
    rf_full: list[dict[str, Any]] = []
    rf_adaptive: list[dict[str, Any]] = []
    warnings: list[str] = []

    if cfg.enable_yolo:
        if yolo_model is None:
            warnings.append("YOLO11n model is not loaded; skipping YOLO detection.")
        else:
            try:
                yolo_full = run_yolo_full_inference(
                    rgb, model=yolo_model, confidence=yolo_conf, imgsz=cfg.yolo_imgsz
                )
            except Exception as exc:
                logger.exception("YOLO full inference failed")
                warnings.append(f"YOLO full-image inference failed: {exc}")

            if cfg.enable_yolo_tiled:
                try:
                    t_size, t_overlap = get_smart_yolo_tile_settings(
                        rgb, default_tile_size=cfg.tile_size, default_overlap=cfg.tile_overlap
                    )
                    yolo_tiled = run_yolo_tiled_inference(
                        rgb,
                        model=yolo_model,
                        confidence=yolo_conf,
                        tile_size=t_size,
                        overlap=t_overlap,
                        imgsz=cfg.yolo_imgsz,
                    )
                except Exception as exc:
                    logger.exception("YOLO tiled inference failed")
                    warnings.append(f"YOLO tiled inference failed: {exc}")

    if cfg.enable_roboflow:
        if not api_key or not api_key.strip():
            warnings.append("ROBOFLOW_API_KEY is not configured; skipping Roboflow detection.")
        else:
            try:
                rf_full = roboflow_infer(
                    rgb,
                    api_key=api_key,
                    model_id=cfg.roboflow_model_id,
                    confidence=rf_conf,
                    timeout=cfg.roboflow_timeout,
                    source_label="Roboflow",
                )
                if cfg.enable_roboflow_adaptive:
                    rf_adaptive = run_adaptive_roboflow_inference(
                        rgb,
                        coarse_detections=rf_full,
                        api_key=api_key,
                        model_id=cfg.roboflow_model_id,
                        confidence=rf_conf,
                        tile_size=cfg.tile_size,
                        overlap=cfg.tile_overlap,
                        timeout=cfg.roboflow_timeout,
                    )
            except RoboflowAPIError as exc:
                logger.warning("Roboflow inference warning: %s", exc)
                warnings.append(str(exc))
            except Exception as exc:
                logger.exception("Unexpected Roboflow error")
                warnings.append(f"Roboflow inference failed: {exc}")

    yolo_raw = yolo_full + yolo_tiled
    rf_raw = rf_full + rf_adaptive
    all_raw = yolo_raw + rf_raw

    merged = merge_class_aware_detections(all_raw, iou_threshold=iou_thresh)
    filtered = [d for d in merged if float(d.get("confidence", 0.0)) >= final_conf]
    verified = apply_verification(filtered)

    return PipelineResult(
        detections=verified,
        yolo_raw=yolo_raw,
        roboflow_raw=rf_raw,
        warnings=warnings,
        stage_counts={
            "yolo_full": len(yolo_full),
            "yolo_tiled": len(yolo_tiled),
            "roboflow_full": len(rf_full),
            "roboflow_adaptive": len(rf_adaptive),
            "merged": len(merged),
            "final": len(verified),
        },
    )
