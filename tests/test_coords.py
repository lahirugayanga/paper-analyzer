import pymupdf
import pytest

from paper_analyzer.models import BBox
from paper_analyzer.utils.coords import (
    clamp_to_page,
    displayed_to_unrotated,
    from_rect,
    is_inside_page,
    normalized_to_points,
    points_to_normalized,
    to_rect,
    unrotated_to_displayed,
    union,
)


def test_normalized_round_trip():
    box = [0.089, 0.064, 0.486, 0.155]
    bbox = normalized_to_points(box, 1, 612, 792)
    assert bbox.page == 1
    assert bbox.x0 == pytest.approx(0.089 * 612)
    assert bbox.y1 == pytest.approx(0.155 * 792)
    assert points_to_normalized(bbox, 612, 792) == pytest.approx(box)


def test_rect_round_trip():
    bbox = BBox(page=2, x0=1, y0=2, x1=3, y1=4)
    assert from_rect(to_rect(bbox), 2) == bbox


def test_normalized_boxes_land_inside_page():
    assert is_inside_page(normalized_to_points([0, 0, 1, 1], 0, 612, 792), 612, 792)


def test_inside_page_rejects_outside_and_empty():
    assert not is_inside_page(BBox(page=0, x0=-10, y0=0, x1=10, y1=10), 100, 100)
    assert not is_inside_page(BBox(page=0, x0=0, y0=0, x1=110, y1=10), 100, 100)
    assert not is_inside_page(BBox(page=0, x0=10, y0=10, x1=10, y1=20), 100, 100)


def test_clamp():
    clamped = clamp_to_page(BBox(page=0, x0=-5, y0=-5, x1=120, y1=50), 100, 100)
    assert (clamped.x0, clamped.y0, clamped.x1, clamped.y1) == (0, 0, 100, 50)


def test_union():
    merged = union([BBox(page=0, x0=0, y0=5, x1=1, y1=6), BBox(page=0, x0=3, y0=1, x1=4, y1=2)])
    assert (merged.x0, merged.y0, merged.x1, merged.y1) == (0, 1, 4, 6)


def test_rotation_round_trip_and_matches_pixmap():
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    drawn = pymupdf.Rect(100, 50, 200, 120)
    page.draw_rect(drawn, color=(1, 0, 0), fill=(1, 0, 0))
    page.set_rotation(90)

    displayed = unrotated_to_displayed(drawn, page)
    assert displayed.width == pytest.approx(70)  # rotated: width and height swap
    assert displayed.height == pytest.approx(100)
    assert tuple(displayed_to_unrotated(displayed, page)) == pytest.approx(tuple(drawn))
    assert page.rect.contains(displayed)

    pix = page.get_pixmap(dpi=72, clip=displayed, alpha=False)
    red, green = pix.pixel(pix.width // 2, pix.height // 2)[:2]
    assert (red, green) == (255, 0)


def test_unrotated_page_is_a_no_op():
    doc = pymupdf.open()
    page = doc.new_page()
    rect = pymupdf.Rect(1, 2, 3, 4)
    assert unrotated_to_displayed(rect, page) == rect
    assert displayed_to_unrotated(rect, page) == rect
