"""Bbox conversion. The internal system is PDF points, origin top-left, as the page is displayed.

On a rotated page PyMuPDF mixes two systems. page.rect and get_pixmap(clip=) use displayed
coordinates; get_text, get_drawings, cluster_drawings, get_image_bbox and show_pdf_page(clip=)
use unrotated ones. Convert with displayed_to_unrotated / unrotated_to_displayed.
"""

from __future__ import annotations

from collections.abc import Sequence

import pymupdf

from paper_analyzer.models import BBox


def normalized_to_points(box: Sequence[float], page: int, width: float, height: float) -> BBox:
    """Convert a [x0, y0, x1, y1] box in page fractions, origin top-left."""
    x0, y0, x1, y1 = box
    return BBox(page=page, x0=x0 * width, y0=y0 * height, x1=x1 * width, y1=y1 * height)


def points_to_normalized(bbox: BBox, width: float, height: float) -> list[float]:
    return [bbox.x0 / width, bbox.y0 / height, bbox.x1 / width, bbox.y1 / height]


def to_rect(bbox: BBox) -> pymupdf.Rect:
    return pymupdf.Rect(bbox.x0, bbox.y0, bbox.x1, bbox.y1)


def from_rect(rect: pymupdf.Rect, page: int) -> BBox:
    return BBox(page=page, x0=rect.x0, y0=rect.y0, x1=rect.x1, y1=rect.y1)


def displayed_to_unrotated(rect: pymupdf.Rect, page: pymupdf.Page) -> pymupdf.Rect:
    return pymupdf.Rect(rect * page.derotation_matrix) if page.rotation else pymupdf.Rect(rect)


def unrotated_to_displayed(rect: pymupdf.Rect, page: pymupdf.Page) -> pymupdf.Rect:
    return pymupdf.Rect(rect * page.rotation_matrix) if page.rotation else pymupdf.Rect(rect)


def clamp_to_page(bbox: BBox, width: float, height: float) -> BBox:
    return BBox(
        page=bbox.page,
        x0=min(max(bbox.x0, 0.0), width),
        y0=min(max(bbox.y0, 0.0), height),
        x1=min(max(bbox.x1, 0.0), width),
        y1=min(max(bbox.y1, 0.0), height),
    )


def is_inside_page(bbox: BBox, width: float, height: float, tolerance: float = 1.0) -> bool:
    return (
        bbox.x0 >= -tolerance
        and bbox.y0 >= -tolerance
        and bbox.x1 <= width + tolerance
        and bbox.y1 <= height + tolerance
        and bbox.x1 > bbox.x0
        and bbox.y1 > bbox.y0
    )


def union(boxes: Sequence[BBox]) -> BBox:
    """Smallest box containing boxes, which must all be on one page."""
    return BBox(
        page=boxes[0].page,
        x0=min(box.x0 for box in boxes),
        y0=min(box.y0 for box in boxes),
        x1=max(box.x1 for box in boxes),
        y1=max(box.y1 for box in boxes),
    )
