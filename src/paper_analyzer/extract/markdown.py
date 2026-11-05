"""Rewrite the engine's Markdown: our image paths, captions under figures, no in-figure text."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from paper_analyzer.engines.base import RawBlock
from paper_analyzer.models import BBox, Figure

_IMAGE_RE = re.compile(r"^!\[[^\]]*\]\(([^)\s]+)\)$")
_LINK_TARGET_RE = re.compile(r"\]\([^)]*\)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)
_PLACEMENT_HEADING = "## Figures not placed in the text"
_MIN_MATCH_CHARS = 4
INSIDE_FRACTION = 0.6


def normalize(text: str) -> str:
    """Letters and digits only, so engine spans and rendered Markdown compare equal."""
    return _NON_ALNUM_RE.sub("", _HTML_TAG_RE.sub("", text)).lower()


def split_paragraphs(markdown: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", markdown) if part.strip()]


def fraction_inside(inner: BBox, outer: BBox) -> float:
    if inner.page != outer.page:
        return 0.0
    width = min(inner.x1, outer.x1) - max(inner.x0, outer.x0)
    height = min(inner.y1, outer.y1) - max(inner.y0, outer.y0)
    area = (inner.x1 - inner.x0) * (inner.y1 - inner.y0)
    if width <= 0 or height <= 0 or area <= 0:
        return 0.0
    return width * height / area


@dataclass
class MarkdownInputs:
    figures: Sequence[Figure]
    figure_refs: Mapping[str, str]  # the engine's image link -> figure id
    other_links: Mapping[str, str] = field(default_factory=dict)  # engine link -> our path, e.g. tables
    dropped_refs: Iterable[str] = ()  # images removed by the filters
    remove_texts: Iterable[str] = ()  # engine captions and in-figure text to take out of the body


def _figure_block(figure: Figure) -> str:
    label = f"Figure {figure.caption.number}" if figure.caption and figure.caption.number else figure.id
    block = f"![{label}]({figure.image_path})"
    if figure.caption:
        block += f"\n\n{figure.caption.text}"
    return block


def rewrite_markdown(markdown: str, inputs: MarkdownInputs, raw_prefix: str = "engine_raw") -> tuple[str, list[str]]:
    """Returns the Markdown and the ids of figures with no place in the text (appended at the end)."""
    figures = {figure.id: figure for figure in inputs.figures}
    dropped = set(inputs.dropped_refs)
    to_remove = {key for key in (normalize(text) for text in inputs.remove_texts) if len(key) >= _MIN_MATCH_CHARS}
    short_labels = {normalize(text) for text in inputs.remove_texts if 0 < len(normalize(text)) < _MIN_MATCH_CHARS}
    placed: set[str] = set()

    # Figures found without an engine link are placed where their caption was, when it is in the text.
    by_caption = {}
    linked = set(inputs.figure_refs.values())
    for figure in inputs.figures:
        if figure.id not in linked and figure.caption:
            by_caption[normalize(figure.caption.text)] = figure.id

    out: list[str] = []
    previous_was_figure = False
    for paragraph in split_paragraphs(markdown):
        image = _IMAGE_RE.match(paragraph)
        if image:
            ref = image.group(1)
            figure_id = inputs.figure_refs.get(ref)
            if figure_id is not None:
                if figure_id not in placed:
                    placed.add(figure_id)
                    out.append(_figure_block(figures[figure_id]))
                previous_was_figure = True
            elif ref in dropped:
                pass
            elif ref in inputs.other_links:
                out.append(f"![]({inputs.other_links[ref]})")
            else:
                out.append(f"![]({raw_prefix}/{ref})")
            continue
        key = normalize(paragraph)
        if key in by_caption and by_caption[key] not in placed:
            figure_id = by_caption[key]
            placed.add(figure_id)
            out.append(_figure_block(figures[figure_id]))
            continue
        if key in to_remove or (previous_was_figure and key in short_labels):
            continue  # a caption or panel label we have already placed, or text inside a figure
        previous_was_figure = False
        out.append(paragraph)

    unplaced = [figure.id for figure in inputs.figures if figure.id not in placed]
    if unplaced:
        out.append(_PLACEMENT_HEADING)
        out.extend(_figure_block(figures[figure_id]) for figure_id in unplaced)
    return "\n\n".join(out) + "\n", unplaced


def page_image_path(page: int) -> str:
    return f"page_images/page_{page:03d}.png"


def _page_marker(page: int) -> str:
    return f"<!-- page image: {page_image_path(page)} -->"


def add_page_markers(markdown: str, blocks: Sequence[RawBlock], figures: Sequence[Figure]) -> str:
    """Name the page image wherever the page changes, so inline equations (no bbox) can be checked against their page.

    Paragraphs are aligned with the engine's blocks in reading order. One with no match stays on the current page, so a
    paragraph continuing from the previous page is marked with the page it starts on.
    """
    anchors: list[tuple[str, int]] = []
    for block in blocks:
        for text in (block.text, block.latex, block.markdown, *(caption.text for caption in block.captions)):
            key = normalize(_LINK_TARGET_RE.sub("]", text or ""))
            if len(key) >= _MIN_MATCH_CHARS:
                anchors.append((key, block.page))

    paragraphs = split_paragraphs(markdown)
    keys = [normalize(_LINK_TARGET_RE.sub("]", paragraph)) for paragraph in paragraphs]
    matcher = SequenceMatcher(None, keys, [key for key, _ in anchors], autojunk=False)
    pages = {
        paragraph_index + offset: anchors[anchor_index + offset][1]
        for paragraph_index, anchor_index, size in matcher.get_matching_blocks()
        for offset in range(size)
    }
    figure_pages = {figure.image_path: figure.bbox.page for figure in figures}

    current = 0
    out = [_page_marker(current)]
    for index, paragraph in enumerate(paragraphs):
        image = _IMAGE_RE.match(paragraph)
        page = figure_pages.get(image.group(1)) if image else pages.get(index)
        if page is not None and page != current:
            out.append(_page_marker(page))
            current = page
        out.append(paragraph)
    return "\n\n".join(out) + "\n"
