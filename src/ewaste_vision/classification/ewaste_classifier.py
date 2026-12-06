"""Map raw detector labels to canonical e-waste classes and unknown status."""

from __future__ import annotations

from src.ewaste_vision.classification.class_mapping import CLASS_MAPPING, normalize_class_name
from src.ewaste_vision.recommendations.ewaste_database import EWASTE_DATABASE

_LOWER_DB_KEYS = {k.lower(): k for k in EWASTE_DATABASE}


def map_to_ewaste_name(raw_name: str | None) -> tuple[str, bool]:
    """Map a raw detector class to (canonical_ewaste_name, is_known_ewaste).

    Unknown or unsupported classes are explicitly preserved with is_known_ewaste=False
    rather than silently discarded.
    """
    normalized = normalize_class_name(raw_name)
    if not normalized:
        return ("Unknown / Unsupported", False)

    if normalized in CLASS_MAPPING:
        return (CLASS_MAPPING[normalized], True)

    if normalized in _LOWER_DB_KEYS:
        return (_LOWER_DB_KEYS[normalized], True)

    for key, canonical in CLASS_MAPPING.items():
        if key in normalized:
            return (canonical, True)

    return ("Unknown / Unsupported", False)
