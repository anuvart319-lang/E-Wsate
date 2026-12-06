"""Input validation for uploaded images and detection settings."""

from __future__ import annotations

import io
from collections.abc import Iterable
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

SUPPORTED_IMAGE_FORMATS = {"JPEG", "JPG", "PNG", "WEBP", "BMP"}


@dataclass(frozen=True)
class ImageValidationResult:
    """Result of validating an uploaded or loaded image."""

    is_valid: bool
    error_message: str | None = None
    width: int = 0
    height: int = 0
    image_format: str | None = None
    file_size_bytes: int = 0


def validate_image_bytes(
    data: bytes,
    filename: str = "",
    max_size_mb: float = 20.0,
    min_dim: int = 32,
    max_dim: int = 8192,
    allowed_formats: Iterable[str] = SUPPORTED_IMAGE_FORMATS,
) -> ImageValidationResult:
    """Validate raw image bytes for size, format, corruption, and dimensions."""
    if not data:
        return ImageValidationResult(
            is_valid=False,
            error_message=f"File '{filename or 'image'}' is empty.",
        )

    size_bytes = len(data)
    max_bytes = int(max_size_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        return ImageValidationResult(
            is_valid=False,
            error_message=(
                f"File '{filename or 'image'}' ({size_bytes / (1024 * 1024):.1f} MB) "
                f"exceeds the {max_size_mb:.0f} MB limit."
            ),
            file_size_bytes=size_bytes,
        )

    try:
        with Image.open(io.BytesIO(data)) as img:
            img.verify()
        with Image.open(io.BytesIO(data)) as img:
            fmt = (img.format or "").upper()
            width, height = img.size
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return ImageValidationResult(
            is_valid=False,
            error_message=f"File '{filename or 'image'}' is corrupted or not a valid image: {exc}",
            file_size_bytes=size_bytes,
        )

    allowed = {f.upper() for f in allowed_formats}
    if fmt not in allowed:
        return ImageValidationResult(
            is_valid=False,
            error_message=(
                f"Unsupported image format '{fmt or 'UNKNOWN'}'. "
                f"Supported formats: {', '.join(sorted(allowed))}."
            ),
            width=width,
            height=height,
            image_format=fmt,
            file_size_bytes=size_bytes,
        )

    if width < min_dim or height < min_dim:
        return ImageValidationResult(
            is_valid=False,
            error_message=(
                f"Image dimensions ({width}x{height}) are too small. "
                f"Minimum required size is {min_dim}x{min_dim} px."
            ),
            width=width,
            height=height,
            image_format=fmt,
            file_size_bytes=size_bytes,
        )

    if width > max_dim or height > max_dim:
        return ImageValidationResult(
            is_valid=False,
            error_message=(
                f"Image dimensions ({width}x{height}) exceed the maximum "
                f"supported size of {max_dim}x{max_dim} px."
            ),
            width=width,
            height=height,
            image_format=fmt,
            file_size_bytes=size_bytes,
        )

    return ImageValidationResult(
        is_valid=True,
        width=width,
        height=height,
        image_format=fmt,
        file_size_bytes=size_bytes,
    )


def validate_confidence(value: float, default: float = 0.20) -> float:
    """Clamp confidence threshold into [0.01, 0.99]."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.01, min(0.99, v))


def validate_iou_threshold(value: float, default: float = 0.45) -> float:
    """Clamp IoU threshold into [0.05, 0.95]."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.05, min(0.95, v))
