"""CSV report builder and exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def build_report_dataframe(detections: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a structured report DataFrame from verified detections."""
    columns = [
        "Detection ID",
        "Device",
        "Category",
        "Confidence",
        "Verification Status",
        "Model Sources",
        "Materials",
        "Handling Concern",
        "Recommended Action",
        "Disposal Guidance",
    ]
    if not detections:
        return pd.DataFrame(columns=columns)

    rows = []
    for idx, det in enumerate(detections, start=1):
        sources = det.get("sources") or [det.get("source", "")]
        rows.append(
            {
                "Detection ID": det.get("object_id", idx),
                "Device": det.get("ewaste_name", "Unknown / Unsupported"),
                "Category": det.get("category", "Unknown / Unsupported"),
                "Confidence": round(float(det.get("confidence", 0.0)), 4),
                "Verification Status": det.get("verification_status", "Needs manual verification"),
                "Model Sources": ", ".join(str(s) for s in sources if s),
                "Materials": det.get("materials", ""),
                "Handling Concern": det.get("handling_concern", ""),
                "Recommended Action": det.get("recommended_action", ""),
                "Disposal Guidance": det.get("disposal_guidance", ""),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def save_csv_report(
    detections: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """Save detection results as a UTF-8 CSV report."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = build_report_dataframe(detections)
    df.to_csv(path, index=False, encoding="utf-8")
    return path
