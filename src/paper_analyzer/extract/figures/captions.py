"""Caption parsing and linking: the engine's link first, then the nearest block matching a regex."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from paper_analyzer.engines.base import RawCaption
from paper_analyzer.models import BBox, Caption

Label = Literal["figure", "table"]

# Beyond the usual "Fig. 3" forms: Roman table numbers ("TABLE I") are the norm in APS journals.
_CAPTION_RE = re.compile(
    r"^\s*(?:(?:Supplementary|Extended\s+Data)\s+)?"
    r"(?P<word>Figs?\.?|Figures?|FIGURES?|FIGS?\.?|Tables?|TABLES?)\s*"
    r"(?P<number>[A-Z]?\d+[a-z]?|[IVXLC]+)\b(?P<punct>[.:]?)(?P<rest>.*)",
    re.DOTALL,
)
_PANEL_LABEL_RE = re.compile(r"^\s*\(?[a-zA-Z]\)[.:]?\s*$|^\s*[a-z][.:]?\s*$")
_SUBCAPTION_RE = re.compile(r"^\s*\([a-z]\)")
_PANEL_MARK_RE = re.compile(r"\(([a-z])\)")
_MAX_SUBCAPTION_CHARS = 120
_BODY_SENTENCE_RE = re.compile(r"\s+(?:\([a-z]\)\s+)?[a-z]{2,}")  # "Figure 3 (a) shows ...": not a caption
_MAX_LINK_DISTANCE_PT = 150.0
_WRONG_SIDE_PENALTY = 3.0


def parse_caption_label(text: str) -> tuple[Label, str] | None:
    """Parse "FIG. 3." style prefixes into ("figure", "3"). None if text does not start with one."""
    match = _CAPTION_RE.match(text)
    if match is None:
        return None
    label: Label = "table" if match["word"].lower().startswith("tab") else "figure"
    return label, match["number"]


def looks_like_caption(text: str) -> bool:
    """Stricter than parse_caption_label: also rejects body sentences such as "Figure 3 shows"."""
    match = _CAPTION_RE.match(text)
    if match is None:
        return False
    return bool(match["punct"]) or _BODY_SENTENCE_RE.match(match["rest"]) is None


def is_panel_label(text: str) -> bool:
    """True for captions that only label or describe one panel: "(c)", or "(a) MNIST"."""
    if _PANEL_LABEL_RE.match(text):
        return True
    return (
        _SUBCAPTION_RE.match(text) is not None
        and len(text) <= _MAX_SUBCAPTION_CHARS
        and parse_caption_label(text) is None
    )


def panel_letter(text: str) -> str | None:
    """The letter of a panel label: "(c)" -> "c"."""
    match = re.match(r"^\s*\(?([a-zA-Z])\)?", text)
    return match.group(1).lower() if match else None


def split_panel_fragments(text: str) -> dict[str, str]:
    """Split "(a) foo (b) bar" into {"a": "foo", "b": "bar"}. Letters must run a, b, c, ... in order."""
    marks: list[tuple[str, int, int]] = []
    expected = "a"
    for match in _PANEL_MARK_RE.finditer(text):
        if match.group(1) == expected:
            marks.append((expected, match.start(), match.end()))
            expected = chr(ord(expected) + 1)
    fragments = {}
    for index, (letter, _, end) in enumerate(marks):
        stop = marks[index + 1][1] if index + 1 < len(marks) else len(text)
        fragments[letter] = text[end:stop].strip(" :;,.\n")
    return fragments


def caption_from_engine(captions: Sequence[RawCaption], expected: Label) -> Caption | None:
    """Join the engine's captions for one figure or table into a Caption (source="layout")."""
    if not captions:
        return None
    text = " ".join(part.text.strip() for part in captions).strip()
    parsed = parse_caption_label(text)
    return Caption(
        text=text,
        label=parsed[0] if parsed else expected,
        number=parsed[1] if parsed else None,
        bbox=captions[0].bbox,
        source="layout",
    )


@dataclass
class TextBox:
    text: str
    bbox: BBox


def _horizontal_overlap(a: BBox, b: BBox) -> float:
    return min(a.x1, b.x1) - max(a.x0, b.x0)


def nearest_caption(target: BBox, expected: Label, boxes: Sequence[TextBox]) -> TextBox | None:
    """Nearest caption-like block on the target's page.

    Figure captions usually sit below and table captions above, so the other side is penalised.
    """
    best: tuple[float, TextBox] | None = None
    for box in boxes:
        if box.bbox.page != target.page or not looks_like_caption(box.text):
            continue
        parsed = parse_caption_label(box.text)
        if parsed is None or parsed[0] != expected or _horizontal_overlap(target, box.bbox) <= 0:
            continue
        below = box.bbox.y0 >= target.y1 - 1
        above = box.bbox.y1 <= target.y0 + 1
        if below:
            distance = box.bbox.y0 - target.y1
        elif above:
            distance = target.y0 - box.bbox.y1
        else:
            continue  # overlaps the target vertically: not a caption of it
        if distance > _MAX_LINK_DISTANCE_PT:
            continue
        preferred = below if expected == "figure" else above
        score = max(distance, 0.0) * (1.0 if preferred else _WRONG_SIDE_PENALTY)
        if best is None or score < best[0]:
            best = (score, box)
    return best[1] if best else None


def link_by_order(figure_pages: Sequence[int], captions: Sequence[TextBox]) -> dict[int, TextBox]:
    """Pair uncaptioned figures with a separate list of captions, as in a "FIGURE CAPTIONS" page.

    Only when the figures all sit on one side of the list and the counts match exactly. Returns a
    map from position in figure_pages to caption. Callers must flag this as an inference.
    """
    if not captions:
        return {}
    first, last = min(box.bbox.page for box in captions), max(box.bbox.page for box in captions)
    for side in (
        [i for i, page in enumerate(figure_pages) if page > last],
        [i for i, page in enumerate(figure_pages) if page < first],
    ):
        if len(side) == len(captions):
            return dict(zip(side, captions))
    return {}


def caption_from_text_box(box: TextBox) -> Caption:
    parsed = parse_caption_label(box.text)
    if parsed is None:
        raise ValueError(f"Not a caption: {box.text[:40]!r}")
    return Caption(
        text=" ".join(box.text.split()),
        label=parsed[0],
        number=parsed[1],
        bbox=box.bbox,
        source="regex",
    )
