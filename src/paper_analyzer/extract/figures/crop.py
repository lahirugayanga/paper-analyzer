"""Raster crops. The padded rect is clamped to the page."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from paper_analyzer.models import BBox
from paper_analyzer.pdf import Page, Rect
from paper_analyzer.utils.coords import to_rect


def padded_rect(page: Page, bbox: BBox, padding: float) -> Rect:
    rect = to_rect(bbox) + (-padding, -padding, padding, padding)
    return rect & page.rect


def render(page: Page, bbox: BBox, dpi: int, padding: float = 0.0) -> Image.Image:
    return page.render(dpi, clip=padded_rect(page, bbox, padding))


def crop_png(page: Page, bbox: BBox, path: Path, dpi: int, padding: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save_png(path, dpi, clip=padded_rect(page, bbox, padding))


def page_png(page: Page, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    page.save_png(path, dpi)
