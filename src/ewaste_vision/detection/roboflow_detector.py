"""Roboflow Serverless REST inference client with safe error handling."""

from __future__ import annotations

import base64
import io
from typing import Any

import requests
from PIL import Image

from src.ewaste_vision.utils.bbox_utils import normalize_bbox
from src.ewaste_vision.utils.image_utils import ensure_rgb
from src.ewaste_vision.utils.logging_config import get_logger

logger = get_logger(__name__)


class RoboflowAPIError(RuntimeError):
    """Raised when Roboflow inference fails."""


def roboflow_infer(
    image: Image.Image,
    api_key: str,
    model_id: str = "e-waste-dataset-r0ojc/43",
    confidence: float = 0.20,
    timeout: int = 30,
    api_url: str = "https://serverless.roboflow.com",
    source_label: str = "Roboflow",
) -> list[dict[str, Any]]:
    """Run Roboflow serverless inference on a PIL image without exposing credentials."""
    if not api_key or not api_key.strip():
        raise RoboflowAPIError("Roboflow API key is not configured.")

    rgb = ensure_rgb(image)
    width, height = rgb.size

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=92)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")

    endpoint = f"{api_url.rstrip('/')}/{model_id.lstrip('/')}"
    params = {
        "api_key": api_key.strip(),
        "confidence": max(1, min(99, int(round(float(confidence) * 100)))),
    }

    try:
        response = requests.post(
            endpoint,
            params=params,
            data=encoded,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=timeout,
        )
    except requests.Timeout as exc:
        raise RoboflowAPIError(f"Roboflow API request timed out after {timeout}s.") from exc
    except requests.RequestException as exc:
        raise RoboflowAPIError("Network error while contacting Roboflow inference API.") from exc

    if response.status_code == 401 or response.status_code == 403:
        raise RoboflowAPIError("Roboflow API authentication failed (check ROBOFLOW_API_KEY).")
    if response.status_code == 429:
        raise RoboflowAPIError("Roboflow API rate limit exceeded. Please retry shortly.")
    if response.status_code >= 400:
        raise RoboflowAPIError(f"Roboflow API returned HTTP {response.status_code}.")

    try:
        payload = response.json()
    except ValueError as exc:
        raise RoboflowAPIError("Roboflow API returned an invalid JSON response.") from exc

    predictions = payload.get("predictions", [])
    if not isinstance(predictions, list):
        raise RoboflowAPIError("Unexpected Roboflow response format: 'predictions' is not a list.")

    detections: list[dict[str, Any]] = []
    for pred in predictions:
        conf = float(pred.get("confidence", 0.0))
        if conf < confidence:
            continue
        raw_class = str(pred.get("class", "unknown"))
        bbox = normalize_bbox(pred, img_width=width, img_height=height)
        detections.append(
            {
                "raw_class": raw_class,
                "confidence": conf,
                "bbox": bbox,
                "source": source_label,
                "sources": [source_label],
            }
        )
    return detections
