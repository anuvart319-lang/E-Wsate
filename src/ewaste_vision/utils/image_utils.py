"""Image conversion, tiling grid, and bounding-box annotation helpers."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from src.ewaste_vision.utils.bbox_utils import normalize_bbox

STATUS_COLORS: dict[str, tuple[int, int, int]] = {
    "Verified by multiple models": (34, 197, 94),     # Green
    "Detected by a single model": (59, 130, 246),     # Blue
    "Low confidence": (245, 158, 11),                 # Amber
    "Needs manual verification": (239, 68, 68),       # Red
}


def ensure_rgb(image: Image.Image) -> Image.Image:
    """Return an RGB copy of the given PIL image."""
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


def image_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """Encode a PIL image into bytes."""
    buf = io.BytesIO()
    ensure_rgb(image).save(buf, format=fmt)
    return buf.getvalue()


def generate_tile_coordinates(
    img_width: int,
    img_height: int,
    tile_size: int = 640,
    overlap: float = 0.20,
) -> list[tuple[int, int, int, int]]:
    """Compute sliding-window tile coordinates covering the full image including edges."""
    tile_size = max(128, int(tile_size))
    overlap = max(0.0, min(0.75, float(overlap)))
    stride = max(64, int(tile_size * (1.0 - overlap)))

    if img_width <= tile_size and img_height <= tile_size:
        return [(0, 0, img_width, img_height)]

    xs = list(range(0, max(1, img_width - tile_size + 1), stride))
    if not xs or xs[-1] + tile_size < img_width:
        xs.append(max(0, img_width - tile_size))

    ys = list(range(0, max(1, img_height - tile_size + 1), stride))
    if not ys or ys[-1] + tile_size < img_height:
        ys.append(max(0, img_height - tile_size))

    coords: list[tuple[int, int, int, int]] = []
    for y1 in ys:
        for x1 in xs:
            x2 = min(img_width, x1 + tile_size)
            y2 = min(img_height, y1 + tile_size)
            coords.append((x1, y1, x2, y2))
    return coords


def draw_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
) -> Image.Image:
    """Render bounding boxes and labels onto a copy of the image."""
    annotated = ensure_rgb(image).copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    width, height = annotated.size

    for det in detections:
        bbox = normalize_bbox(det["bbox"], img_width=width, img_height=height)
        x1, y1, x2, y2 = bbox
        status = det.get("verification_status", "Detected by a single model")
        color = STATUS_COLORS.get(status, (34, 197, 94))

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        obj_id = det.get("object_id", "")
        name = det.get("ewaste_name") or det.get("raw_class", "Object")
        conf = float(det.get("confidence", 0.0))
        prefix = f"#{obj_id} " if obj_id else ""
        label = f"{prefix}{name} ({conf:.0%})"

        text_bbox = draw.textbbox((x1, y1), label, font=font)
        tw = text_bbox[2] - text_bbox[0]
        th = text_bbox[3] - text_bbox[1]
        pad = 4
        bg_y1 = max(0, y1 - th - pad * 2)
        bg_y2 = bg_y1 + th + pad * 2
        draw.rectangle([x1, bg_y1, x1 + tw + pad * 2, bg_y2], fill=color)
        draw.text((x1 + pad, bg_y1 + pad), label, fill=(255, 255, 255), font=font)

    return annotated
