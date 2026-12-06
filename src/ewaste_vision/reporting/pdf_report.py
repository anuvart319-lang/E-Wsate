"""ReportLab PDF management report generator."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src.ewaste_vision.analytics.statistics import compute_detection_summary


def create_pdf_report(
    detections: list[dict[str, Any]],
    output_path: str | Path,
    annotated_image: Image.Image | None = None,
    title: str = "E-Waste Vision AI — Detection & Recycling Report",
) -> Path:
    """Generate a formatted PDF report with summary metrics, annotated image, and recommendations."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "EWasteTitle",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#14532d"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "EWasteH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#166534"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = styles["BodyText"]
    cell_style = ParagraphStyle("Cell", parent=styles["BodyText"], fontSize=8, leading=10)

    story: list[Any] = []
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    story.append(Paragraph(title, title_style))
    story.append(Paragraph(f"Generated: {timestamp}", body_style))
    story.append(Spacer(1, 8))

    summary = compute_detection_summary(detections)
    story.append(Paragraph("Summary Statistics", h2_style))
    summary_data = [
        ["Total Detected Objects", str(summary["total_objects"])],
        ["Unique Categories", str(summary["unique_categories"])],
        ["Multi-Model Verified", str(summary["multi_model_agreement_count"])],
        ["Low Confidence (< 0.35)", str(summary["low_confidence_count"])],
        ["Unknown / Unsupported", str(summary["unknown_object_count"])],
        ["Average Confidence", f"{summary['average_confidence']:.1%}"],
    ]
    summary_table = Table(summary_data, colWidths=[90 * mm, 80 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f0fdf4")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 10))

    if summary["category_counts"]:
        story.append(Paragraph("Category Distribution", h2_style))
        cat_rows = [["Category", "Count"]] + [
            [k, str(v)] for k, v in sorted(summary["category_counts"].items())
        ]
        cat_table = Table(cat_rows, colWidths=[110 * mm, 60 * mm])
        cat_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#166534")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(cat_table)
        story.append(Spacer(1, 10))

    if annotated_image is not None:
        story.append(Paragraph("Annotated Detection Output", h2_style))
        img_buf = io.BytesIO()
        rgb_img = annotated_image.convert("RGB")
        rgb_img.save(img_buf, format="PNG")
        img_buf.seek(0)
        w, h = rgb_img.size
        max_w = 170 * mm
        scale = min(1.0, max_w / max(1, w))
        rl_img = RLImage(img_buf, width=w * scale, height=h * scale)
        story.append(rl_img)
        story.append(Spacer(1, 10))

    story.append(Paragraph("Detection Details & Recommendations", h2_style))
    if not detections:
        story.append(Paragraph("No detections recorded in this report.", body_style))
    else:
        det_rows = [
            ["ID", "Device", "Category", "Conf.", "Verification", "Recommended Action"]
        ]
        for det in detections:
            det_rows.append(
                [
                    str(det.get("object_id", "")),
                    Paragraph(str(det.get("ewaste_name", "")), cell_style),
                    Paragraph(str(det.get("category", "")), cell_style),
                    f"{float(det.get('confidence', 0.0)):.0%}",
                    Paragraph(str(det.get("verification_status", "")), cell_style),
                    Paragraph(str(det.get("recommended_action", "")), cell_style),
                ]
            )
        det_table = Table(
            det_rows,
            colWidths=[10 * mm, 26 * mm, 28 * mm, 14 * mm, 34 * mm, 64 * mm],
            repeatRows=1,
        )
        det_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14532d")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(det_table)

    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "<b>Safety & Accuracy Disclaimer:</b> Detections and recycling recommendations are "
            "generated automatically from visual computer-vision predictions. Model agreement does "
            "not guarantee correctness, and visual inspection cannot determine internal battery "
            "health or physical damage. Always perform manual verification and data erasure before "
            "refurbishment or disposal.",
            body_style,
        )
    )

    doc.build(story)
    return path
