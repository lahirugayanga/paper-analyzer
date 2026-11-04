"""Split multi-panel figures, only when the panel count matches the caption's (a)(b)... letters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import pymupdf
from PIL import Image

from paper_analyzer.extract.figures.captions import panel_letter
from paper_analyzer.extract.figures.crop import render
from paper_analyzer.extract.figures.locate import FigureCandidate
from paper_analyzer.models import BBox
from paper_analyzer.utils.coords import from_rect, to_rect, unrotated_to_displayed

_DETECT_DPI = 100
_INK_THRESHOLD = 245
_GAP_KERNELS_PT = (20.0, 14.0, 10.0, 7.0, 5.0, 3.5, 2.5)  # large first: prefers the widest gutters
_FRAGMENT_FRACTION = 0.04  # labels and stray marks, absorbed into the nearest panel
_VECTOR_TOLERANCES_PT = (10.0, 6.0, 3.0)
_LABEL_REACH_PT = 30.0


@dataclass
class PanelSplit:
    boxes: dict[str, BBox]  # letter -> box
    assumed_order: bool  # letters assigned by reading order, not by labels found on the page


def _absorb_fragments(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Merge boxes much smaller than the largest into their nearest neighbour."""
    if len(boxes) < 2:
        return boxes
    largest = max((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
    panels = [box for box in boxes if (box[2] - box[0]) * (box[3] - box[1]) >= _FRAGMENT_FRACTION * largest]
    fragments = [box for box in boxes if box not in panels]
    for fragment in fragments:
        cx, cy = (fragment[0] + fragment[2]) / 2, (fragment[1] + fragment[3]) / 2

        def distance(panel: tuple[int, int, int, int]) -> float:
            dx = max(panel[0] - cx, 0, cx - panel[2])
            dy = max(panel[1] - cy, 0, cy - panel[3])
            return float(np.hypot(dx, dy))

        index = min(range(len(panels)), key=lambda i: distance(panels[i]))
        panel = panels[index]
        panels[index] = (
            min(panel[0], fragment[0]),
            min(panel[1], fragment[1]),
            max(panel[2], fragment[2]),
            max(panel[3], fragment[3]),
        )
    return panels


def components_by_gap(image: Image.Image, gap_px: int) -> list[tuple[int, int, int, int]]:
    """Regions of ink separated by whitespace gaps wider than gap_px. Boxes are (x0, y0, x1, y1)."""
    gray = np.array(image.convert("L"))
    mask = (gray < _INK_THRESHOLD).astype(np.uint8)
    kernel = np.ones((max(gap_px, 1), max(gap_px, 1)), np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask, kernel), connectivity=8)
    boxes = []
    for label in range(1, count):
        x, y, width, height, _ = stats[label]
        boxes.append((int(x), int(y), int(x + width), int(y + height)))
    return _absorb_fragments(boxes)


def _boxes_from_raster(page: pymupdf.Page, figure_bbox: BBox, count: int) -> list[BBox] | None:
    image = render(page, figure_bbox, _DETECT_DPI)
    scale = 72 / _DETECT_DPI
    for gap_pt in _GAP_KERNELS_PT:
        boxes = components_by_gap(image, round(gap_pt / scale))
        if len(boxes) == count:
            return [
                BBox(
                    page=figure_bbox.page,
                    x0=figure_bbox.x0 + x0 * scale,
                    y0=figure_bbox.y0 + y0 * scale,
                    x1=figure_bbox.x0 + x1 * scale,
                    y1=figure_bbox.y0 + y1 * scale,
                )
                for x0, y0, x1, y1 in boxes
            ]
    return None


def _boxes_from_drawings(page: pymupdf.Page, figure_bbox: BBox, count: int) -> list[BBox] | None:
    clip = to_rect(figure_bbox)
    if page.rotation:
        clip = pymupdf.Rect(clip * page.derotation_matrix)
    for tolerance in _VECTOR_TOLERANCES_PT:
        clusters = page.cluster_drawings(clip=clip, x_tolerance=tolerance, y_tolerance=tolerance)
        rects = [unrotated_to_displayed(pymupdf.Rect(rect), page) for rect in clusters]
        rects = [rect for rect in rects if rect.width > 10 and rect.height > 10]
        if len(rects) == count:
            return [from_rect(rect, figure_bbox.page) for rect in rects]
    return None


def reading_order(boxes: Sequence[BBox]) -> list[BBox]:
    """Rows top to bottom, each left to right."""
    remaining = sorted(boxes, key=lambda box: box.y0)
    ordered: list[BBox] = []
    while remaining:
        top = remaining[0]
        middle = (top.y0 + top.y1) / 2
        row = [box for box in remaining if box.y0 <= middle]
        ordered.extend(sorted(row, key=lambda box: box.x0))
        remaining = [box for box in remaining if box not in row]
    return ordered


def _page_panel_labels(page: pymupdf.Page, bbox: BBox) -> dict[str, BBox]:
    """Text labels "(a)", "(b)" on the page inside or just around the figure."""
    rect = to_rect(bbox) + (-_LABEL_REACH_PT, -_LABEL_REACH_PT, _LABEL_REACH_PT, _LABEL_REACH_PT)
    labels: dict[str, BBox] = {}
    for x0, y0, x1, y1, word, *_ in page.get_text("words"):
        if len(word) == 3 and word[0] == "(" and word[2] == ")" and word[1].isalpha():
            box = unrotated_to_displayed(pymupdf.Rect(x0, y0, x1, y1), page)
            if rect.contains(box):
                labels.setdefault(word[1].lower(), from_rect(box, bbox.page))
    return labels


def _distance(a: BBox, b: BBox) -> float:
    dx = max(a.x0 - b.x1, b.x0 - a.x1, 0.0)
    dy = max(a.y0 - b.y1, b.y0 - a.y1, 0.0)
    return float(np.hypot(dx, dy))


def _assign_letters(
    boxes: list[BBox], letters: list[str], located_labels: dict[str, BBox]
) -> tuple[dict[str, BBox], bool]:
    """Assign letters by nearest label when that is one-to-one, otherwise by reading order."""
    if set(letters) <= set(located_labels):
        assignment = {}
        for letter in letters:
            label = located_labels[letter]
            assignment[letter] = min(range(len(boxes)), key=lambda i: _distance(boxes[i], label))
        if len(set(assignment.values())) == len(letters):
            return {letter: boxes[index] for letter, index in assignment.items()}, False
    return dict(zip(letters, reading_order(boxes))), True


def split_panels(page: pymupdf.Page, candidate: FigureCandidate, kind: str, letters: list[str]) -> PanelSplit | None:
    """Find one box per letter. None if no method gives a matching count."""
    count = len(letters)
    if count < 2:
        return None
    boxes = None
    if len(candidate.members) == count:
        boxes = list(candidate.members)
    if boxes is None and kind in ("vector", "mixed"):
        boxes = _boxes_from_drawings(page, candidate.bbox, count)
    if boxes is None:
        boxes = _boxes_from_raster(page, candidate.bbox, count)
    if boxes is None:
        return None

    located = _page_panel_labels(page, candidate.bbox)
    for label in candidate.panel_labels:
        letter = panel_letter(label.text)
        if letter and label.bbox:
            located[letter] = label.bbox
    assigned, assumed = _assign_letters(boxes, letters, located)
    return PanelSplit(boxes=assigned, assumed_order=assumed)
