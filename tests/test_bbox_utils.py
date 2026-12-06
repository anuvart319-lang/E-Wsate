"""Tests for bounding box normalization and IoU calculations."""

import pytest

from src.ewaste_vision.utils.bbox_utils import bbox_area, calculate_iou, normalize_bbox


def test_normalize_bbox_list_and_clip() -> None:
    assert normalize_bbox([-10, 5, 120, 90], img_width=100, img_height=80) == [0.0, 5.0, 100.0, 80.0]


def test_normalize_bbox_roboflow_center_format() -> None:
    bbox = normalize_bbox({"x": 50, "y": 40, "width": 20, "height": 10})
    assert bbox == [40.0, 35.0, 60.0, 45.0]


def test_normalize_bbox_invalid_raises() -> None:
    with pytest.raises(ValueError):
        normalize_bbox({"foo": 1})


def test_calculate_iou_identical_and_disjoint() -> None:
    assert calculate_iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert calculate_iou([0, 0, 10, 10], [20, 20, 30, 30]) == pytest.approx(0.0)


def test_calculate_iou_partial_overlap() -> None:
    iou = calculate_iou([0, 0, 10, 10], [5, 0, 15, 10])
    # Intersection = 5*10 = 50; Union = 100 + 100 - 50 = 150
    assert iou == pytest.approx(50.0 / 150.0)
    assert bbox_area([0, 0, 10, 10]) == 100.0
