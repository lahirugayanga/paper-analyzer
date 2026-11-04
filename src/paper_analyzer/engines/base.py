"""Engine interface. Everything downstream consumes RawResult, never engine-specific output."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from paper_analyzer.models import BBox

BlockType = Literal["figure", "table", "equation", "text", "title", "furniture", "reference"]


class RawCaption(BaseModel):
    text: str
    bbox: BBox | None = None


class RawBlock(BaseModel):
    type: BlockType
    page: int
    bbox: BBox
    text: str | None = None  # text with inline equations as $...$
    latex: str | None = None  # display equations
    inline_latex: list[str] = []
    html: str | None = None  # tables
    markdown: str | None = None  # tables
    image_ref: str | None = None  # how the engine's Markdown links this block's image
    captions: list[RawCaption] = []  # may include bare panel labels such as "(a)"


class RawResult(BaseModel):
    markdown: str
    blocks: list[RawBlock]
    page_sizes: list[tuple[float, float]]  # (width, height) in points, indexed by page
    engine: str
    engine_version: str
    backend: str
    device: str
    raw_dir: str
    notes: list[str] = []  # anything the engine had to work around, for the QA report


class EngineError(Exception):
    pass


class Engine(ABC):
    @abstractmethod
    def convert(self, pdf: Path, workdir: Path) -> RawResult:
        """Convert pdf, keeping the engine's untouched output under workdir."""
