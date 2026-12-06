"""Tests for image and threshold validation."""

import io

from PIL import Image

from src.ewaste_vision.utils.validators import (
    validate_confidence,
    validate_image_bytes,
    validate_iou_threshold,
)


def _make_png_bytes(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(100, 150, 100)).save(buf, format="PNG")
    return buf.getvalue()


def test_validate_valid_image() -> None:
    res = validate_image_bytes(_make_png_bytes(128, 128), filename="test.png")
    assert res.is_valid is True
    assert res.width == 128
    assert res.image_format == "PNG"


def test_validate_too_small_and_corrupted() -> None:
    small = validate_image_bytes(_make_png_bytes(16, 16), filename="tiny.png", min_dim=32)
    assert small.is_valid is False

    corrupt = validate_image_bytes(b"not-an-image", filename="bad.png")
    assert corrupt.is_valid is False


def test_validate_thresholds() -> None:
    assert validate_confidence(1.5) == 0.99
    assert validate_confidence(-0.5) == 0.01
    assert validate_iou_threshold(0.45) == 0.45
