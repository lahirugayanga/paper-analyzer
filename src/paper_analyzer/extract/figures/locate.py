"""Locate figures: engine blocks first, PyMuPDF drawings and images where the engine found nothing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
import pymupdf

from paper_analyzer.engines.base import RawBlock, RawCaption
from paper_analyzer.extract.figures.captions import TextBox, is_panel_label
from paper_analyzer.models import BBox
from paper_analyzer.utils.coords import (
    displayed_to_unrotated,
    from_rect,
    to_rect,
    unrotated_to_displayed,
    union,
)

_SIBLING_GAP_PT = 36.0  # MinerU splits multi-panel figures into sibling blocks closer than this
_LABEL_REACH_PT = 30.0  # a panel label further than this from its block is not part of the crop
_CLUSTER_MERGE_GAP_PT = 10.0
_THIN_PT = 6.0  # rules and fraction bars
_TEXT_REACH_PT = 18.0  # tick labels, axis titles and legends just outside a drawing cluster
_MAX_TEXT_COVERAGE = 0.5  # a cluster mostly under engine text is a boxed theorem or code listing
_SCANNED_IMAGE_COVERAGE = 0.85
_MIN_TEXT_CHARS = 20
_INK_LEVEL = 128
_INK_JOIN_PT = 5  # joins the letters of one label
_INK_MIN_AREA_PT2 = 60
_INK_REACH_PT = 40.0
_INK_AVOID_MARGIN_PT = 3


@dataclass
class FigureCandidate:
    bbox: BBox
    members: list[BBox] = field(default_factory=list)  # the engine's sub-blocks
    image_refs: list[str] = field(default_factory=list)  # links in the engine's Markdown
    captions: list[RawCaption] = field(default_factory=list)  # whole-figure captions from the engine
    panel_labels: list[RawCaption] = field(default_factory=list)  # "(a)", "(b) MNIST", ...
    source: Literal["engine", "fallback"] = "engine"


def is_scanned_page(page: pymupdf.Page) -> bool:
    """No text layer, or one image covering the page (scans with a hidden OCR layer)."""
    unrotated_page = displayed_to_unrotated(page.rect, page)
    covering = any(
        abs(pymupdf.Rect(info["bbox"]) & unrotated_page) >= _SCANNED_IMAGE_COVERAGE * abs(page.rect)
        for info in page.get_image_info()
    )
    if covering:
        return True
    has_text = len(page.get_text().strip()) >= _MIN_TEXT_CHARS
    return not has_text and bool(page.get_images())


def expand_to_ink(page: pymupdf.Page, bbox: BBox, avoid: list[BBox]) -> BBox:
    """Grow bbox over nearby marks, for scans: an axis title has no text span to find.

    Marks are skipped if they are text the engine read (avoid), tiny (scanner specks) or touch the
    page edge (scanner shadows).
    """
    pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    mask = (gray < _INK_LEVEL).astype(np.uint8)
    for box in avoid:
        # With a margin: a leftover edge of a text block would otherwise count as a mark.
        y0, y1 = int(box.y0) - _INK_AVOID_MARGIN_PT, int(box.y1) + _INK_AVOID_MARGIN_PT
        x0, x1 = int(box.x0) - _INK_AVOID_MARGIN_PT, int(box.x1) + _INK_AVOID_MARGIN_PT
        mask[max(y0, 0) : y1 + 1, max(x0, 0) : x1 + 1] = 0
    joined = cv2.dilate(mask, np.ones((_INK_JOIN_PT, _INK_JOIN_PT), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)

    rect = to_rect(bbox)
    result = pymupdf.Rect(rect)
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        mark = pymupdf.Rect(int(x), int(y), int(x + width), int(y + height))
        touches_edge = mark.x0 <= 1 or mark.y0 <= 1 or mark.x1 >= pix.width - 1 or mark.y1 >= pix.height - 1
        if touches_edge or area < _INK_MIN_AREA_PT2 or rect.contains(mark):
            continue
        dx = max(rect.x0 - mark.x1, mark.x0 - rect.x1, 0.0)
        dy = max(rect.y0 - mark.y1, mark.y0 - rect.y1, 0.0)
        if max(dx, dy) <= _INK_REACH_PT:
            result |= mark
    return from_rect(result & page.rect, bbox.page)


def _candidate_from_block(block: RawBlock) -> FigureCandidate:
    labels = [caption for caption in block.captions if is_panel_label(caption.text)]
    return FigureCandidate(
        bbox=block.bbox,
        members=[block.bbox],
        image_refs=[block.image_ref] if block.image_ref else [],
        captions=[caption for caption in block.captions if not is_panel_label(caption.text)],
        panel_labels=labels,
    )


def _gaps(a: BBox, b: BBox) -> tuple[float, float]:
    return max(0.0, a.x0 - b.x1, b.x0 - a.x1), max(0.0, a.y0 - b.y1, b.y0 - a.y1)


def _can_merge(orphan: FigureCandidate, target: FigureCandidate, obstacles: list[BBox]) -> bool:
    """Is orphan another panel of target's figure? Close, same column, nothing between them."""
    dx, dy = _gaps(orphan.bbox, target.bbox)
    if max(dx, dy) > _SIBLING_GAP_PT:
        return False
    for caption in target.captions:
        # A figure's caption spans its panels, so one that misses orphan is a neighbour's caption.
        if caption.bbox and (caption.bbox.x1 <= orphan.bbox.x0 or caption.bbox.x0 >= orphan.bbox.x1):
            return False
    span = to_rect(union([orphan.bbox, target.bbox]))
    between = obstacles + [caption.bbox for caption in target.captions if caption.bbox]
    return not any(span.contains(to_rect(box)) for box in between)


def _absorb(target: FigureCandidate, orphan: FigureCandidate) -> None:
    target.bbox = union([target.bbox, orphan.bbox])
    target.members.extend(orphan.members)
    target.image_refs.extend(orphan.image_refs)
    target.panel_labels.extend(orphan.panel_labels)
    target.captions.extend(orphan.captions)


def _merge_siblings(items: list[FigureCandidate], obstacles: list[BBox]) -> list[FigureCandidate]:
    """Merge caption-less blocks into a neighbouring block, repeating until nothing changes."""
    merged = True
    while merged:
        merged = False
        for orphan in [item for item in items if not item.captions]:
            targets = [item for item in items if item is not orphan and _can_merge(orphan, item, obstacles)]
            if not targets:
                continue
            target = min(targets, key=lambda item: (not item.captions, max(_gaps(orphan.bbox, item.bbox))))
            if not target.captions and not (orphan.panel_labels and target.panel_labels):
                continue  # two uncaptioned, unlabelled neighbours may well be separate figures
            _absorb(target, orphan)
            items.remove(orphan)
            merged = True
            break
    return items


def _include_labels(candidate: FigureCandidate) -> None:
    """Grow the crop over labels such as "(c)" that sit outside the image body."""
    boxes = [candidate.bbox]
    for label in candidate.panel_labels:
        if label.bbox is None:
            continue
        if max(_gaps(label.bbox, candidate.bbox)) <= _LABEL_REACH_PT:
            boxes.append(label.bbox)
    candidate.bbox = union(boxes)


def candidates_from_engine(blocks: list[RawBlock]) -> list[FigureCandidate]:
    """One candidate per figure, in the engine's reading order, with sibling blocks merged."""
    result: list[FigureCandidate] = []
    pages = sorted({block.page for block in blocks if block.type == "figure"})
    for page in pages:
        items = [_candidate_from_block(b) for b in blocks if b.page == page and b.type == "figure"]
        obstacles = [b.bbox for b in blocks if b.page == page and b.type in ("text", "title", "table", "equation")]
        for candidate in _merge_siblings(items, obstacles):
            _include_labels(candidate)
            result.append(candidate)
    return result


def _merge_rects(rects: list[pymupdf.Rect], gap: float) -> list[pymupdf.Rect]:
    """Merge rects that overlap or come within gap of each other."""
    pending = [pymupdf.Rect(rect) for rect in rects]
    changed = True
    while changed:
        changed = False
        out: list[pymupdf.Rect] = []
        for rect in pending:
            grown = rect + (-gap, -gap, gap, gap)
            for existing in out:
                if grown.intersects(existing):
                    existing |= rect
                    changed = True
                    break
            else:
                out.append(rect)
        pending = out
    return pending


def _is_thin(rect: pymupdf.Rect) -> bool:
    return rect.width < _THIN_PT or rect.height < _THIN_PT


def graphic_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    """Drawing clusters and embedded images, displayed coordinates, without rules and hairlines."""
    rects = [pymupdf.Rect(cluster) for cluster in page.cluster_drawings()]
    rects += [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
    displayed = [unrotated_to_displayed(rect, page) & page.rect for rect in rects]
    return [rect for rect in displayed if not rect.is_empty and not _is_thin(rect)]


def _covered_fraction(rect: pymupdf.Rect, boxes: list[pymupdf.Rect]) -> float:
    area = abs(rect)
    if area == 0:
        return 1.0
    return min(1.0, sum(abs(rect & box) for box in boxes) / area)


def _expand_to_text(page: pymupdf.Page, rect: pymupdf.Rect, avoid: list[pymupdf.Rect]) -> pymupdf.Rect:
    """Pull in text lines just outside rect: tick labels, axis titles, legends."""
    result = pymupdf.Rect(rect)
    reach = rect + (-_TEXT_REACH_PT, -_TEXT_REACH_PT, _TEXT_REACH_PT, _TEXT_REACH_PT)
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            box = unrotated_to_displayed(pymupdf.Rect(line["bbox"]), page)
            if not box.intersects(reach) or box.width > rect.width:
                continue
            center = (box.tl + box.br) / 2
            if any(other.contains(center) for other in avoid):
                continue
            result |= box
    return result


def fallback_candidates(
    page: pymupdf.Page,
    number: int,
    blocks: list[RawBlock],
    known: list[FigureCandidate],
    min_area: float,
) -> list[FigureCandidate]:
    """Graphics on a page that no engine block accounts for."""
    if is_scanned_page(page):
        return []  # the only graphic is the page itself
    on_page = [block for block in blocks if block.page == number]
    known_rects = [to_rect(item.bbox) for item in known if item.bbox.page == number]
    known_rects += [to_rect(block.bbox) for block in on_page if block.type in ("table", "equation")]
    text_rects = [to_rect(block.bbox) for block in on_page if block.type in ("text", "title", "reference", "furniture")]
    text_rects += [to_rect(c.bbox) for block in on_page for c in block.captions if c.bbox]

    # Stray page-sized paths enclose real figures, so also drop anything holding most of a known box.
    rects = [
        rect
        for rect in graphic_rects(page)
        if _covered_fraction(rect, known_rects) < 0.5
        and not any(_covered_fraction(known, [rect]) >= 0.5 for known in known_rects)
    ]
    result = []
    for rect in _merge_rects(rects, _CLUSTER_MERGE_GAP_PT):
        if abs(rect) < min_area or _covered_fraction(rect, text_rects) > _MAX_TEXT_COVERAGE:
            continue
        expanded = _expand_to_text(page, rect, text_rects)
        result.append(FigureCandidate(bbox=from_rect(expanded, number), source="fallback"))
    return result


def has_unexplained_graphics(page: pymupdf.Page, number: int, blocks: list[RawBlock], min_area: float) -> bool:
    """True if the page has a graphic that no table, equation or text block accounts for."""
    if is_scanned_page(page):
        return False  # the only graphic is the page itself
    explained = [to_rect(block.bbox) for block in blocks if block.page == number and block.type != "figure"]
    return any(
        abs(rect) >= min_area and _covered_fraction(rect, explained) < _MAX_TEXT_COVERAGE
        for rect in graphic_rects(page)
    )


def page_text_boxes(page: pymupdf.Page, number: int) -> list[TextBox]:
    """The page's text blocks, displayed coordinates."""
    boxes = []
    for x0, y0, x1, y1, text, _, block_type in page.get_text("blocks"):
        if block_type == 0 and text.strip():
            rect = unrotated_to_displayed(pymupdf.Rect(x0, y0, x1, y1), page)
            boxes.append(TextBox(text=text, bbox=from_rect(rect, number)))
    return boxes


def classify_kind(page: pymupdf.Page, bbox: BBox, scanned: bool) -> Literal["raster", "vector", "mixed", "scanned", "unknown"]:
    if scanned:
        return "scanned"
    rect = to_rect(bbox)
    images = [unrotated_to_displayed(pymupdf.Rect(info["bbox"]), page) for info in page.get_image_info()]
    drawings = [unrotated_to_displayed(pymupdf.Rect(item["rect"]), page) for item in page.get_drawings()]
    has_image = any(not (rect & image).is_empty for image in images)
    has_drawing = any(not (rect & drawing).is_empty for drawing in drawings)
    if has_image and has_drawing:
        return "mixed"
    if has_image:
        return "raster"
    if has_drawing:
        return "vector"
    return "unknown"
