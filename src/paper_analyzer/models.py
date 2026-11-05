"""Data models. All bboxes are PDF points, origin top-left, 0-indexed pages."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class BBox(BaseModel):
    page: int
    x0: float
    y0: float
    x1: float
    y1: float


class Caption(BaseModel):
    text: str
    label: Literal["figure", "table"]
    number: str | None  # "3", "S2", "A1" etc.
    bbox: BBox | None
    source: Literal["layout", "regex"]


class Panel(BaseModel):
    letter: str  # "a", "b", ...
    bbox: BBox
    image_path: str
    caption_fragment: str | None


class Figure(BaseModel):
    id: str  # "fig_0001"
    bbox: BBox
    kind: Literal["raster", "vector", "mixed", "scanned", "unknown"]
    image_path: str
    vector_path: str | None
    caption: Caption | None
    panels: list[Panel] = []
    description: str | None = None  # from analyze/vision.py


class Table(BaseModel):
    id: str
    bbox: BBox
    image_path: str
    html: str | None
    markdown: str | None
    caption: Caption | None


class Equation(BaseModel):
    id: str
    bbox: BBox | None
    latex: str
    display: bool
    page: int | None = None  # also set for inline equations, which have no bbox
    image_path: str | None
    compiles: bool | None  # None = not checked


class QAIssue(BaseModel):
    severity: Literal["info", "warning", "error"]
    code: str  # e.g. "CAPTION_MISSING", "FIG_NUMBER_GAP"
    message: str
    ref: str | None = None  # figure/table/equation id
    page_image: str | None = None  # the page to check this against; None if it has no single page


class Document(BaseModel):
    source: str
    sha256: str
    pages: int
    markdown_path: str
    figures: list[Figure]
    tables: list[Table]
    equations: list[Equation]
    qa: list[QAIssue]
