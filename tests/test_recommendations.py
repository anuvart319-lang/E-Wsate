"""Tests for e-waste database and recommendation engine."""

from src.ewaste_vision.recommendations import (
    generate_recommendation,
    get_ewaste_info,
    search_ewaste_database,
)


def test_known_device_info_and_warnings() -> None:
    info = get_ewaste_info("Laptop")
    assert info["category"] == "Computing Device"

    rec = generate_recommendation(
        {"object_id": 1, "ewaste_name": "Laptop", "raw_class": "laptop", "is_known_ewaste": True}
    )
    joined_warnings = " ".join(rec["safety_warnings"])
    assert "Battery handling warning" in joined_warnings
    assert "Data removal reminder" in joined_warnings


def test_unknown_device_avoids_unsupported_recycling_advice() -> None:
    rec = generate_recommendation(
        {
            "object_id": 2,
            "ewaste_name": "Unknown / Unsupported",
            "raw_class": "sofa",
            "is_known_ewaste": False,
        }
    )
    assert rec["category"] == "Unknown / Unsupported"
    assert "Manual verification required" in rec["recycling_recommendation"]


def test_search_ewaste_database() -> None:
    results = search_ewaste_database(query="lithium", category="Communication Device")
    assert any(r["device"] == "Mobile Phone" for r in results)
