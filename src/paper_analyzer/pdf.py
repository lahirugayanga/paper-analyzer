"""PDF access. Every other module reads PDFs through this one, so the PDF library can be replaced here alone.

The library is PyMuPDF (AGPL-3.0, or a commercial license from Artifex). Nothing outside this module imports it.

All coordinates are PDF points, origin top-left, as the page is displayed. On a rotated page PyMuPDF mixes two
systems: page.rect and get_pixmap(clip=) use displayed coordinates, while get_text, get_drawings, cluster_drawings,
get_image_info and show_pdf_page(clip=) use unrotated ones. This module converts at the boundary, so callers only
ever see displayed coordinates.
"""

from __future__ import annotations

import ctypes
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Union

import pymupdf
from PIL import Image


def _f32(value: float) -> float:
    return ctypes.c_float(value).value


class Point(NamedTuple):
    x: float
    y: float


class Rect:
    """An axis-aligned box. Empty when x0 >= x1 or y0 >= y1.

    The operators follow PyMuPDF's Rect exactly, so results do not change with the library. That includes rounding
    intersections, unions and point tests to 32-bit floats, because MuPDF stores rects that way. There is no
    in-place `|=`: `a |= b` rebinds a to a new Rect, as with PyMuPDF.
    """

    __slots__ = ("x0", "y0", "x1", "y1")

    def __init__(self, *args: float | Sequence[float]) -> None:
        if not args:
            values: Sequence[float] = (0.0, 0.0, 0.0, 0.0)
        elif len(args) == 1:
            values = tuple(args[0])  # type: ignore[arg-type]
        else:
            values = args  # type: ignore[assignment]
        if len(values) != 4:
            raise ValueError(f"Rect needs 4 values, got {len(values)}")
        self.x0, self.y0, self.x1, self.y1 = (float(value) for value in values)

    def __iter__(self) -> Iterator[float]:
        return iter((self.x0, self.y0, self.x1, self.y1))

    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> float:
        return (self.x0, self.y0, self.x1, self.y1)[index]

    def __eq__(self, other: object) -> bool:
        if not hasattr(other, "__len__") or len(other) != 4:  # type: ignore[arg-type]
            return False
        return tuple(self) == tuple(float(value) for value in other)  # type: ignore[union-attr]

    def __hash__(self) -> int:
        return hash(tuple(self))

    def __repr__(self) -> str:
        return f"Rect{tuple(self)}"

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def is_empty(self) -> bool:
        return self.x0 >= self.x1 or self.y0 >= self.y1

    @property
    def center(self) -> Point:
        return Point((self.x0 + self.x1) / 2, (self.y0 + self.y1) / 2)

    def __abs__(self) -> float:
        """Area; 0 when empty."""
        return 0.0 if self.is_empty else (self.x1 - self.x0) * (self.y1 - self.y0)

    def __add__(self, offsets: Sequence[float]) -> Rect:
        """Add (dx0, dy0, dx1, dy1) to the corners: r + (-p, -p, p, p) pads by p."""
        dx0, dy0, dx1, dy1 = offsets
        return Rect(self.x0 + dx0, self.y0 + dy0, self.x1 + dx1, self.y1 + dy1)

    def __and__(self, other: Sequence[float]) -> Rect:
        """Intersection. Disjoint rects give an empty rect, not an error."""
        other = Rect(other)
        if other.is_empty:
            return other
        if self.is_empty:
            return Rect(self)
        return Rect(
            _f32(max(self.x0, other.x0)),
            _f32(max(self.y0, other.y0)),
            _f32(min(self.x1, other.x1)),
            _f32(min(self.y1, other.y1)),
        )

    def __or__(self, other: Sequence[float]) -> Rect:
        """Union. An empty side is ignored."""
        other = Rect(other)
        if other.is_empty:
            return Rect(self)
        if self.is_empty:
            return other
        return Rect(
            _f32(min(self.x0, other.x0)),
            _f32(min(self.y0, other.y0)),
            _f32(max(self.x1, other.x1)),
            _f32(max(self.y1, other.y1)),
        )

    def intersects(self, other: Sequence[float]) -> bool:
        other = Rect(other)
        return (
            not self.is_empty
            and not other.is_empty
            and self.x0 < other.x1
            and other.x0 < self.x1
            and self.y0 < other.y1
            and other.y0 < self.y1
        )

    def contains(self, item: Sequence[float]) -> bool:
        """A point (x, y), right and bottom edges excluded, or a rect, all edges included."""
        if len(item) == 2:
            x, y = (_f32(value) for value in item)
            return _f32(self.x0) <= x < _f32(self.x1) and _f32(self.y0) <= y < _f32(self.y1)
        other = Rect(item)
        return self.x0 <= other.x0 <= other.x1 <= self.x1 and self.y0 <= other.y0 <= other.y1 <= self.y1


@dataclass(frozen=True)
class TextItem:
    """A text block or word."""

    rect: Rect
    text: str


@dataclass(frozen=True)
class Span:
    """A run of text in one font."""

    rect: Rect
    text: str
    size: float


@dataclass(frozen=True)
class Drawing:
    """One vector path. items are ("l", p0, p1), ("c", p0, p1, p2, p3) or ("re", Rect); other kinds are left out."""

    rect: Rect
    items: list[tuple]
    stroke: tuple[float, ...] | None
    fill: tuple[float, ...] | None
    filled: bool  # painted with its fill colour, not only outlined
    dashes: str  # PDF dash syntax, "[3 2] 0"; "[] 0" or empty when solid


Source = Union[str, Path, bytes]


class Document:
    """An open PDF. Use as a context manager, or call close()."""

    def __init__(self, source: Source) -> None:
        self._doc = pymupdf.open(stream=source) if isinstance(source, bytes) else pymupdf.open(source)

    def __enter__(self) -> Document:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._doc.close()

    def __len__(self) -> int:
        return len(self._doc)

    def __getitem__(self, number: int) -> Page:
        return Page(self._doc, self._doc[number])

    def __iter__(self) -> Iterator[Page]:
        for number in range(len(self)):
            yield self[number]


def open_pdf(source: Source) -> Document:
    """Open a PDF from a path or from its bytes."""
    return Document(source)


class Page:
    def __init__(self, doc: pymupdf.Document, page: pymupdf.Page) -> None:
        self._doc = doc
        self._page = page

    @property
    def rect(self) -> Rect:
        """The page as displayed: origin (0, 0), width and height swapped on a quarter turn."""
        return Rect(self._page.rect)

    def _to_displayed(self, rect: Sequence[float]) -> Rect:
        unrotated = pymupdf.Rect(rect)
        return Rect(unrotated * self._page.rotation_matrix if self._page.rotation else unrotated)

    def _to_unrotated(self, rect: Rect) -> pymupdf.Rect:
        displayed = pymupdf.Rect(tuple(rect))
        return pymupdf.Rect(displayed * self._page.derotation_matrix) if self._page.rotation else displayed

    def _point(self, point: pymupdf.Point) -> tuple[float, float]:
        moved = point * self._page.rotation_matrix if self._page.rotation else point
        return (moved.x, moved.y)

    def _pixmap(self, dpi: int, clip: Rect | None, gray: bool) -> pymupdf.Pixmap:
        options: dict = {"dpi": dpi, "alpha": False}
        if clip is not None:
            options["clip"] = pymupdf.Rect(tuple(clip))
        if gray:
            options["colorspace"] = pymupdf.csGRAY
        return self._page.get_pixmap(**options)

    # Rendering

    def render(self, dpi: int, clip: Rect | None = None, gray: bool = False) -> Image.Image:
        """The page, or the clip of it, as an RGB image, or 8-bit grayscale ("L") when gray is set."""
        pix = self._pixmap(dpi, clip, gray)
        return Image.frombytes("L" if gray else "RGB", (pix.width, pix.height), pix.samples)

    def save_png(self, path: Path, dpi: int, clip: Rect | None = None) -> None:
        """Render to a PNG file. The parent folder must exist."""
        self._pixmap(dpi, clip, False).save(path)

    def save_vector_crop(self, rect: Rect, path: Path, svg: bool = False) -> None:
        """Save rect as a one-page PDF at path, and as a sibling .svg if svg is set.

        The content is clipped, not removed: the file still holds the whole page's content.
        """
        target = pymupdf.open()
        try:
            out_page = target.new_page(width=rect.width, height=rect.height)
            out_page.show_pdf_page(
                out_page.rect,
                self._doc,
                self._page.number,
                clip=self._to_unrotated(rect),
                rotate=self._page.rotation,
            )
            target.save(path, garbage=3, deflate=True)
            if svg:
                path.with_suffix(".svg").write_text(out_page.get_svg_image(text_as_path=False), encoding="utf-8")
        finally:
            target.close()

    # Text

    def text(self) -> str:
        """All the page's text, in the PDF's order."""
        return self._page.get_text()

    def text_blocks(self) -> list[TextItem]:
        """Text blocks, as the library groups them."""
        return [
            TextItem(self._to_displayed((x0, y0, x1, y1)), text)
            for x0, y0, x1, y1, text, _, block_type in self._page.get_text("blocks")
            if block_type == 0
        ]

    def text_lines(self) -> list[Rect]:
        """The box of each text line."""
        return [
            self._to_displayed(line["bbox"])
            for block in self._page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
        ]

    def words(self) -> list[TextItem]:
        """Words, split on whitespace."""
        return [TextItem(self._to_displayed((x0, y0, x1, y1)), word) for x0, y0, x1, y1, word, *_ in self._page.get_text("words")]

    def spans(self) -> list[Span]:
        """Runs of text in one font and size."""
        return [
            Span(self._to_displayed(span["bbox"]), span["text"], span["size"])
            for block in self._page.get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for span in line["spans"]
        ]

    # Images and drawings

    def has_images(self) -> bool:
        """True if the page uses any embedded image."""
        return bool(self._page.get_images())

    def image_rects(self) -> list[Rect]:
        """Where each embedded image is drawn."""
        return [self._to_displayed(info["bbox"]) for info in self._page.get_image_info()]

    def drawing_rects(self) -> list[Rect]:
        """The box of each vector path."""
        return [self._to_displayed(drawing["rect"]) for drawing in self._page.get_drawings()]

    def drawings(self) -> list[Drawing]:
        """Every vector path with its segments."""
        result = []
        for drawing in self._page.get_drawings():
            items: list[tuple] = []
            for item in drawing["items"]:
                kind = item[0]
                if kind == "l":
                    items.append(("l", self._point(item[1]), self._point(item[2])))
                elif kind == "c":
                    items.append(("c", *(self._point(item[index]) for index in range(1, 5))))
                elif kind == "re":
                    items.append(("re", self._to_displayed(item[1])))
            fill = drawing.get("fill")
            result.append(
                Drawing(
                    rect=self._to_displayed(drawing["rect"]),
                    items=items,
                    stroke=drawing.get("color"),
                    fill=fill,
                    filled=fill is not None and "f" in (drawing.get("type") or ""),
                    dashes=drawing.get("dashes") or "",
                )
            )
        return result

    def drawing_clusters(self, clip: Rect | None = None, tolerance: float | None = None) -> list[Rect]:
        """Boxes around groups of vector paths that lie within tolerance of each other, optionally only inside clip."""
        options: dict = {}
        if clip is not None:
            options["clip"] = self._to_unrotated(clip)
        if tolerance is not None:
            options["x_tolerance"] = options["y_tolerance"] = tolerance
        return [self._to_displayed(cluster) for cluster in self._page.cluster_drawings(**options)]
