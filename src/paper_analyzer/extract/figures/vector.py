"""Vector crops: a one-page PDF sized to the figure, optionally an SVG."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from paper_analyzer.extract.figures.crop import padded_rect
from paper_analyzer.models import BBox
from paper_analyzer.utils.coords import displayed_to_unrotated


def export_vector(
    doc: pymupdf.Document,
    page: pymupdf.Page,
    bbox: BBox,
    path: Path,
    padding: float,
    svg: bool = False,
) -> None:
    """Save bbox as a PDF at path, and as a sibling .svg if svg is set."""
    rect = padded_rect(page, bbox, padding)
    target = pymupdf.open()
    try:
        out_page = target.new_page(width=rect.width, height=rect.height)
        out_page.show_pdf_page(
            out_page.rect,
            doc,
            page.number,
            clip=displayed_to_unrotated(rect, page),
            rotate=page.rotation,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        target.save(path, garbage=3, deflate=True)
        if svg:
            path.with_suffix(".svg").write_text(out_page.get_svg_image(text_as_path=False), encoding="utf-8")
    finally:
        target.close()
