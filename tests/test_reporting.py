"""Tests for CSV and PDF report generation."""

from pathlib import Path

from PIL import Image

from src.ewaste_vision.reporting import build_report_dataframe, create_pdf_report, save_csv_report


def test_build_report_dataframe_and_save_csv(tmp_path: Path) -> None:
    dets = [
        {
            "object_id": 1,
            "ewaste_name": "Mobile Phone",
            "category": "Communication Device",
            "confidence": 0.88,
            "verification_status": "Verified by multiple models",
            "sources": ["YOLO11n", "Roboflow"],
            "materials": "Glass, aluminium, lithium-ion battery",
            "handling_concern": "Lithium-ion battery",
            "recommended_action": "Erase data and recycle.",
            "disposal_guidance": "Use authorized e-waste collection.",
        }
    ]
    df = build_report_dataframe(dets)
    assert len(df) == 1
    assert df.iloc[0]["Device"] == "Mobile Phone"

    csv_path = save_csv_report(dets, tmp_path / "report.csv")
    assert csv_path.exists()
    assert "Mobile Phone" in csv_path.read_text(encoding="utf-8")


def test_create_pdf_report(tmp_path: Path) -> None:
    img = Image.new("RGB", (200, 150), color=(200, 220, 200))
    pdf_path = create_pdf_report([], tmp_path / "report.pdf", annotated_image=img)
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 500
