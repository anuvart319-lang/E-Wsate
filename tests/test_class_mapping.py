"""Tests for class name normalization and e-waste mapping."""

from src.ewaste_vision.classification import map_to_ewaste_name, normalize_class_name


def test_normalize_class_name() -> None:
    assert normalize_class_name("  Cell_Phone-2  ") == "cell phone 2"
    assert normalize_class_name("USB__Flash--Drive") == "usb flash drive"
    assert normalize_class_name(None) == ""


def test_map_known_ewaste_classes() -> None:
    assert map_to_ewaste_name("cell phone") == ("Mobile Phone", True)
    assert map_to_ewaste_name("laptop") == ("Laptop", True)
    assert map_to_ewaste_name("hard_drive") == ("HDD", True)


def test_map_unknown_object_preserved() -> None:
    name, is_known = map_to_ewaste_name("banana")
    assert name == "Unknown / Unsupported"
    assert is_known is False
