"""YOLO11n model loading and full-image inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from src.ewaste_vision.utils.bbox_utils import normalize_bbox
from src.ewaste_vision.utils.image_utils import ensure_rgb
from src.ewaste_vision.utils.logging_config import get_logger

logger = get_logger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when YOLO model weights cannot be loaded."""


def get_preferred_device() -> str:
    """Select CUDA or MPS if available, otherwise CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def load_yolo_model(model_path: str | Path) -> Any:
    """Load a YOLO model from a local path with clear error reporting."""
    path = Path(model_path)
    if not path.exists():
        raise ModelLoadError(
            f"YOLO model weights not found at '{path}'. "
            "Place 'yolo11n.pt' in the models/ directory or set YOLO_MODEL_PATH."
        )
    try:
        from ultralytics import YOLO

        model = YOLO(str(path))
        logger.info("Loaded YOLO model from %s", path)
        return model
    except Exception as exc:
        raise ModelLoadError(f"Failed to load YOLO model from '{path}': {exc}") from exc


def run_yolo_full_inference(
    image: Image.Image,
    model: Any,
    confidence: float = 0.15,
    imgsz: int = 640,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run YOLO11n inference on the full image."""
    if model is None:
        return []

    rgb = ensure_rgb(image)
    width, height = rgb.size
    chosen_device = device or get_preferred_device()

    try:
        results = model.predict(
            source=rgb,
            conf=float(confidence),
            imgsz=int(imgsz),
            device=chosen_device,
            verbose=False,
        )
    except Exception as exc:
        logger.warning("YOLO full-image inference failed on device '%s': %s", chosen_device, exc)
        if chosen_device != "cpu":
            results = model.predict(
                source=rgb,
                conf=float(confidence),
                imgsz=int(imgsz),
                device="cpu",
                verbose=False,
            )
        else:
            raise

    detections: list[dict[str, Any]] = []
    for res in results:
        names = getattr(res, "names", getattr(model, "names", {}))
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            coords = [float(v) for v in box.xyxy[0].tolist()]
            raw_class = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(cls_id)
            detections.append(
                {
                    "raw_class": raw_class,
                    "confidence": conf,
                    "bbox": normalize_bbox(coords, img_width=width, img_height=height),
                    "source": "YOLO11n",
                    "sources": ["YOLO11n"],
                }
            )
    return detections
