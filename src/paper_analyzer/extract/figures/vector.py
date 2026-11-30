"""Vector crops: a one-page PDF sized to the figure, optionally an SVG."""

from __future__ import annotations

from pathlib import Path

from paper_analyzer.extract.figures.crop import padded_rect
from paper_analyzer.models import BBox
from paper_analyzer.pdf import Page


def export_vector(page: Page, bbox: BBox, path: Path, padding: float, svg: bool = False) -> None:
    """Save bbox as a PDF at path, and as a sibling .svg if svg is set."""
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save_vector_crop(padded_rect(page, bbox, padding), path, svg)
