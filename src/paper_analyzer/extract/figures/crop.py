"""Raster crops. The padded rect is clamped to the page."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from PIL import Image

from paper_analyzer.models import BBox
from paper_analyzer.utils.coords import to_rect


def padded_rect(page: pymupdf.Page, bbox: BBox, padding: float) -> pymupdf.Rect:
    rect = to_rect(bbox) + (-padding, -padding, padding, padding)
    return rect & page.rect


def render(page: pymupdf.Page, bbox: BBox, dpi: int, padding: float = 0.0) -> Image.Image:
    pix = page.get_pixmap(clip=padded_rect(page, bbox, padding), dpi=dpi, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def crop_png(page: pymupdf.Page, bbox: BBox, path: Path, dpi: int, padding: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(clip=padded_rect(page, bbox, padding), dpi=dpi, alpha=False).save(path)


def page_png(page: pymupdf.Page, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    page.get_pixmap(dpi=dpi, alpha=False).save(path)
