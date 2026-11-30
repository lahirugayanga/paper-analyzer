"""PDF access. Every other module reads PDFs through this one, so the PDF libraries can be replaced here alone.

The libraries are pypdfium2 (Apache-2.0 / BSD-3-Clause) for page geometry, rendering and vector crops, and
pdfplumber (MIT, on pdfminer.six) for text, vector paths and image positions. Nothing outside this module imports
them.

All coordinates are PDF points, origin top-left, as the page is displayed: the CropBox, turned by the page's
/Rotate. pdfplumber already turns pages but measures from the MediaBox, so its coordinates are shifted to the
CropBox here.

pdfplumber reports characters, not words or lines; this module groups them. The grouping is close to MuPDF's
but not identical, so text boxes can differ from what PyMuPDF gave by a few points. pdfminer also splits a path
into one object per subpath; they are joined back here, so a Drawing is one path, as in PyMuPDF.
"""

from __future__ import annotations

import io
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Union

import numpy as np
import pdfminer.glyphlist
import pdfplumber
import pypdfium2 as pdfium
from pdfminer.layout import LTContainer, LTItem, LTPage
from pdfminer.pdfinterp import PDFPageInterpreter
from PIL import Image
from pdfplumber.page import PDFPageAggregatorWithMarkedContent

# Text grouping, as fractions of the font size.
_WORD_GAP = 0.15  # in a line without space characters, a wider gap starts a new word
_SPACED_WORD_GAP = 0.5  # in a line with them, only a gap this wide does: letter spacing is not a word break
_LINE_GAP = 2.0  # a wider gap starts a new line; typed captions put 1.5 em after "Fig. 3."
_SPAN_GAP = 1.0  # a wider gap ends a span, so tick labels in one row stay separate numbers
# Characters on one line overlap vertically by at least this fraction of the shorter one. It is low because math
# fonts give boxes far off the baseline: a | beside a τ can overlap it by under a third.
_LINE_OVERLAP = 0.2
_BLOCK_GAP = 0.6  # lines further apart than this fraction of their height start a new block
_RECT_TOLERANCE_PT = 0.01  # corners closer than this count as aligned when recognising rectangles

# TeX's Computer Modern fonts name some glyphs outside the Adobe Glyph List, and pdfminer then falls back to a
# letter: the ket |ψ⟩ reads "|ψi". MuPDF knows these names. Only names pdfminer lacks are added.
_TEX_GLYPHS = {
    "angbracketleft": "⟨",
    "angbracketright": "⟩",
    "bardbl": "‖",
    "circledot": "⊙",
    "circledivide": "⊘",
    "diamondmath": "⋄",
    "epsilon1": "ε",
    "follows": "≻",
    "followsequal": "⪰",
    "greatermuch": "≫",
    "lessmuch": "≪",
    "lessorapproxeql": "⪅",
    "lscript": "ℓ",
    "mapsto": "↦",
    "minusplus": "∓",
    "precedes": "≺",
    "precedesequal": "⪯",
    "turnstileleft": "⊢",
    "turnstileright": "⊣",
    "unionsq": "⊔",
    "intersectionsq": "⊓",
    "wreathproduct": "≀",
    **{f"parenleft{size}": "(" for size in ("big", "Big", "bigg", "Bigg")},
    **{f"parenright{size}": ")" for size in ("big", "Big", "bigg", "Bigg")},
    **{f"bracketleft{size}": "[" for size in ("big", "Big", "bigg", "Bigg")},
    **{f"bracketright{size}": "]" for size in ("big", "Big", "bigg", "Bigg")},
    **{f"braceleft{size}": "{" for size in ("big", "Big", "bigg", "Bigg")},
    **{f"braceright{size}": "}" for size in ("big", "Big", "bigg", "Bigg")},
    **{f"radical{size}": "√" for size in ("", "big", "Big", "bigg", "Bigg")},
    "summationtext": "∑",
    "summationdisplay": "∑",
    "producttext": "∏",
    "productdisplay": "∏",
    "integraltext": "∫",
    "integraldisplay": "∫",
}
for _name, _char in _TEX_GLYPHS.items():
    pdfminer.glyphlist.glyphname2unicode.setdefault(_name, _char)


class Point(NamedTuple):
    x: float
    y: float


class Rect:
    """An axis-aligned box. Empty when x0 >= x1 or y0 >= y1.

    The operators follow PyMuPDF's Rect, which the code using them was written against. There is no in-place `|=`:
    `a |= b` rebinds a to a new Rect.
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
        return Rect(max(self.x0, other.x0), max(self.y0, other.y0), min(self.x1, other.x1), min(self.y1, other.y1))

    def __or__(self, other: Sequence[float]) -> Rect:
        """Union. An empty side is ignored."""
        other = Rect(other)
        if other.is_empty:
            return Rect(self)
        if self.is_empty:
            return other
        return Rect(min(self.x0, other.x0), min(self.y0, other.y0), max(self.x1, other.x1), max(self.y1, other.y1))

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
            x, y = item
            return self.x0 <= x < self.x1 and self.y0 <= y < self.y1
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
    """One vector path. items are ("l", p0, p1), ("c", p0, p1, p2, p3) or ("re", Rect)."""

    rect: Rect  # around every point, control points included
    items: list[tuple]
    stroke: tuple[float, ...] | None  # RGB, 0 to 1; None when not stroked
    fill: tuple[float, ...] | None  # RGB, 0 to 1; None when not filled
    filled: bool
    dashes: str  # PDF dash syntax, "[ 3 2 ] 0"; "[] 0" when solid, empty when not stroked


Source = Union[str, Path, bytes]


class Document:
    """An open PDF. Use as a context manager, or call close()."""

    def __init__(self, source: Source) -> None:
        self._pdfium = pdfium.PdfDocument(source if isinstance(source, bytes) else str(source))
        try:
            self._plumber = pdfplumber.open(io.BytesIO(source) if isinstance(source, bytes) else source)
        except Exception:
            self._pdfium.close()
            raise
        self._pages: dict[int, Page] = {}

    def __enter__(self) -> Document:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for page in self._pages.values():
            page._pdfium.close()
        self._pages.clear()
        self._plumber.close()
        self._pdfium.close()

    def __len__(self) -> int:
        return len(self._pdfium)

    def __getitem__(self, number: int) -> Page:
        if number < 0:
            number += len(self)
        if not 0 <= number < len(self):
            raise IndexError(f"page {number} not in document")
        if number not in self._pages:
            self._pages[number] = Page(self, number)
        return self._pages[number]

    def __iter__(self) -> Iterator[Page]:
        for number in range(len(self)):
            yield self[number]


def open_pdf(source: Source) -> Document:
    """Open a PDF from a path or from its bytes."""
    return Document(source)


def _to_display(x: float, y: float, box: Sequence[float], rotation: int) -> tuple[float, float]:
    """PDF user space (y up) to displayed coordinates of box (y down), turned clockwise by rotation."""
    x0, y0, x1, y1 = box
    if rotation == 90:
        return y - y0, x - x0
    if rotation == 180:
        return x1 - x, y - y0
    if rotation == 270:
        return y1 - y, x1 - x
    return x - x0, y1 - y


def _to_user(x: float, y: float, box: Sequence[float], rotation: int) -> tuple[float, float]:
    """The inverse of _to_display."""
    x0, y0, x1, y1 = box
    if rotation == 90:
        return y + x0, x + y0
    if rotation == 180:
        return x1 - x, y + y0
    if rotation == 270:
        return x1 - y, y1 - x
    return x + x0, y1 - y


def _rgb(color: object) -> tuple[float, ...] | None:
    """A pdfplumber colour as RGB: gray, RGB and CMYK are converted; patterns and others give None."""
    if isinstance(color, (int, float)):
        return (float(color),) * 3
    if not isinstance(color, (tuple, list)) or not all(isinstance(value, (int, float)) for value in color):
        return None
    if len(color) == 1:
        return (float(color[0]),) * 3
    if len(color) == 3:
        return tuple(float(value) for value in color)
    if len(color) == 4:
        c, m, y, k = color
        return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    return None


def _pdf_number(value: float) -> str:
    """As MuPDF writes numbers: shortest float32 form, no leading zero (".5")."""
    text = np.format_float_positional(np.float32(value), trim="-")
    return text.replace("0.", ".", 1) if text.startswith(("0.", "-0.")) else text


def _dash_string(dash: object, stroked: bool) -> str:
    if not stroked:
        return ""
    if not dash:
        return "[] 0"
    array, phase = dash
    if not array:
        return "[] 0"
    return "[ " + " ".join(_pdf_number(value) for value in array) + " ] " + _pdf_number(phase)


@dataclass
class _Char:
    text: str
    rect: Rect
    size: float
    font: str
    upright: bool


@dataclass
class _Line:
    upright: bool
    chars: list[_Char] = field(default_factory=list)
    spaced: list[bool] = field(default_factory=list)  # per character: a space character came before it
    words: list[list[_Char]] = field(default_factory=list)
    rect: Rect = field(default_factory=Rect)

    @property
    def size(self) -> float:
        return max(char.size for char in self.chars)

    @property
    def text(self) -> str:
        return " ".join("".join(char.text for char in word) for word in self.words)


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def _bounds(chars: Sequence[_Char]) -> Rect:
    return Rect(
        min(char.rect.x0 for char in chars),
        min(char.rect.y0 for char in chars),
        max(char.rect.x1 for char in chars),
        max(char.rect.y1 for char in chars),
    )


def _gap(first: _Char, second: _Char, upright: bool) -> float:
    """Space between two characters along their line, either way: text can run backwards, as on a page turned
    upside down, or up or down. Negative when they overlap."""
    a, b = first.rect, second.rect
    if upright:
        return max(b.x0 - a.x1, a.x0 - b.x1)
    return max(b.y0 - a.y1, a.y0 - b.y1)


def _continues_line(line: _Line, char: _Char) -> bool:
    """Same direction, beside the line's last character, and not across a gutter."""
    if char.upright != line.upright:
        return False
    box, rect = line.rect, char.rect
    if line.upright:
        across = _overlap(box.y0, box.y1, rect.y0, rect.y1)
        shorter = min(box.y1 - box.y0, rect.y1 - rect.y0)
    else:
        across = _overlap(box.x0, box.x1, rect.x0, rect.x1)
        shorter = min(box.x1 - box.x0, rect.x1 - rect.x0)
    last = line.chars[-1]
    return across >= _LINE_OVERLAP * shorter and _gap(last, char, line.upright) <= _LINE_GAP * max(char.size, last.size)


def _split_words(line: _Line) -> None:
    """At space characters where the line has them, as in most PDFs; at gaps where it has none, as in TeX output."""
    has_spaces = any(line.spaced[1:])
    line.words = [[line.chars[0]]]
    for previous, char, spaced in zip(line.chars, line.chars[1:], line.spaced[1:]):
        gap = _gap(previous, char, line.upright) / max(char.size, previous.size, 1e-6)
        if spaced or gap > (_SPACED_WORD_GAP if has_spaces else _WORD_GAP):
            line.words.append([])
        line.words[-1].append(char)


def _group_lines(chars: Sequence[_Char]) -> list[_Line]:
    """Characters in content order into lines and words. Whitespace characters only mark word breaks."""
    lines: list[_Line] = []
    current: _Line | None = None
    spaced = False
    for char in chars:
        if not char.text.strip():
            spaced = True
            continue
        if current is not None and _continues_line(current, char):
            current.chars.append(char)
            current.spaced.append(spaced)
            current.rect = current.rect | char.rect if not char.rect.is_empty else current.rect
        else:
            current = _Line(upright=char.upright, chars=[char], spaced=[False], rect=Rect(char.rect))
            lines.append(current)
        spaced = False
    for line in lines:
        _split_words(line)
    return lines


def _continues_block(block: list[_Line], line: _Line) -> bool:
    last = block[-1]
    if line.upright != last.upright or not line.upright:
        return False  # vertical text: one line per block
    box = _bounds([char for item in block for char in item.chars])
    height = max(line.rect.y1 - line.rect.y0, last.rect.y1 - last.rect.y0)
    gap = line.rect.y0 - last.rect.y1
    return _overlap(box.x0, box.x1, line.rect.x0, line.rect.x1) > 0 and -0.5 * height <= gap <= _BLOCK_GAP * height


def _group_blocks(lines: Sequence[_Line]) -> list[list[_Line]]:
    blocks: list[list[_Line]] = []
    for line in lines:
        if blocks and _continues_block(blocks[-1], line):
            blocks[-1].append(line)
        else:
            blocks.append([line])
    return blocks


def _spans(line: _Line) -> list[Span]:
    """Runs of one font and size within a line, ending at wide gaps. A space joins words of the same run."""
    spans: list[Span] = []
    run: list[_Char] = []
    text = ""
    for index, word in enumerate(line.words):
        for position, char in enumerate(word):
            if run and (
                char.font != run[-1].font
                or round(char.size, 2) != round(run[-1].size, 2)
                or _gap(run[-1], char, line.upright) > _SPAN_GAP * max(char.size, run[-1].size)
            ):
                spans.append(Span(_bounds(run), text, run[-1].size))
                run, text = [], ""
            if run and position == 0 and index > 0:
                text += " "
            run.append(char)
            text += char.text
    if run:
        spans.append(Span(_bounds(run), text, run[-1].size))
    return spans


def _as_rect(path: Sequence[tuple]) -> Rect | None:
    """A closed path of four axis-aligned sides, as a Rect; None for any other path."""
    ops = [command[0] for command in path]
    points = [command[1] for command in path if command[0] in ("m", "l")]
    closed = ops[-1:] == ["h"]
    if closed:
        ops = ops[:-1]
    if ops == ["m", "l", "l", "l", "l"] and math.dist(points[0], points[-1]) <= _RECT_TOLERANCE_PT:
        points, closed = points[:-1], True
    if not closed or ops[:4] != ["m", "l", "l", "l"] or len(points) != 4:
        return None
    for (ax, ay), (bx, by) in zip(points, points[1:] + points[:1]):
        if abs(ax - bx) > _RECT_TOLERANCE_PT and abs(ay - by) > _RECT_TOLERANCE_PT:
            return None
    xs, ys = [x for x, _ in points], [y for _, y in points]
    return Rect(min(xs), min(ys), max(xs), max(ys))


class _PathTaggingAggregator(PDFPageAggregatorWithMarkedContent):
    """pdfplumber's device, also tagging each object with the number of the path it came from."""

    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self._paths = 0
        self._splitting = False

    def paint_path(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        if self._splitting:  # pdfminer calls itself once per subpath
            super().paint_path(*args, **kwargs)
            return
        self._paths += 1
        container = self.cur_item
        start = len(container._objs)
        self._splitting = True
        try:
            super().paint_path(*args, **kwargs)
        finally:
            self._splitting = False
        for obj in container._objs[start:]:
            obj.paper_analyzer_path = self._paths  # type: ignore[attr-defined]


def _layout(page: pdfplumber.page.Page) -> LTPage:
    """As pdfplumber's Page.layout, with the path-tagging device."""
    device = _PathTaggingAggregator(page.pdf.rsrcmgr, pageno=page.page_number, laparams=page.pdf.laparams)
    PDFPageInterpreter(page.pdf.rsrcmgr, device).process_page(page.page_obj)
    return device.get_result()


def _leaves(objects: Sequence[LTItem]) -> Iterator[LTItem]:
    for obj in objects:
        if isinstance(obj, LTContainer):
            yield from _leaves(list(obj))
        else:
            yield obj


@dataclass
class _Layout:
    chars: list[_Char]
    images: list[Rect]
    drawings: list[Drawing]
    lines: list[_Line]


class Page:
    def __init__(self, doc: Document, number: int) -> None:
        self.number = number
        self._doc = doc
        self._pdfium = doc._pdfium[number]
        self._plumber = doc._plumber.pages[number]
        self._rotation = self._pdfium.get_rotation() % 360
        self._cropbox = self._pdfium.get_cropbox()
        width, height = self._pdfium.get_size()
        self._rect = Rect(0, 0, width, height)
        # pdfplumber's coordinates are turned, but measured from the MediaBox and offset by the corner of its own
        # (turned) MediaBox. Remove that offset, then move from the MediaBox to the CropBox.
        media = self._pdfium.get_mediabox()
        crop_origin = _to_display(0.0, 0.0, self._cropbox, self._rotation)
        media_origin = _to_display(0.0, 0.0, media, self._rotation)
        self._shift = (
            crop_origin[0] - media_origin[0] - float(self._plumber.mediabox[0]),
            crop_origin[1] - media_origin[1] - float(self._plumber.mediabox[1]),
        )
        self._layout: _Layout | None = None

    @property
    def rect(self) -> Rect:
        """The page as displayed: origin (0, 0), width and height swapped on a quarter turn."""
        return Rect(self._rect)

    # Rendering

    def render(self, dpi: int, clip: Rect | None = None, gray: bool = False) -> Image.Image:
        """The page, or the clip of it, as an RGB image, or 8-bit grayscale ("L") when gray is set."""
        mode = "L" if gray else "RGB"
        scale = dpi / 72
        clip = self._rect if clip is None else clip & self._rect
        # Pixel edges rounded outward, as MuPDF does, so a crop keeps its edge pixels.
        width, height = math.ceil(self._rect.x1 * scale), math.ceil(self._rect.y1 * scale)  # as pypdfium2 sizes the page
        left, top = math.floor(clip.x0 * scale + 0.001), math.floor(clip.y0 * scale + 0.001)
        right = min(math.ceil(clip.x1 * scale - 0.001), width)
        bottom = min(math.ceil(clip.y1 * scale - 0.001), height)
        if clip.is_empty or right <= left or bottom <= top:
            return Image.new(mode, (0, 0))
        # pypdfium2 takes the crop in points and rounds each side up to whole pixels: half a pixel short lands on them.
        crop = tuple((pixels - 0.5) / scale for pixels in (left, height - bottom, width - right, top))
        bitmap = self._pdfium.render(scale=scale, crop=crop, grayscale=gray)
        image = bitmap.to_pil()
        return image if image.mode == mode else image.convert(mode)

    def save_png(self, path: Path, dpi: int, clip: Rect | None = None) -> None:
        """Render to a PNG file. The parent folder must exist."""
        self.render(dpi, clip).save(path, format="PNG", dpi=(dpi, dpi))

    def save_vector_crop(self, rect: Rect, path: Path) -> None:
        """Save rect as a one-page PDF at path.

        The content is clipped, not removed: the file still holds the whole page's content.
        """
        corners = [_to_user(x, y, self._cropbox, self._rotation) for x, y in ((rect.x0, rect.y0), (rect.x1, rect.y1))]
        box = (
            min(x for x, _ in corners),
            min(y for _, y in corners),
            max(x for x, _ in corners),
            max(y for _, y in corners),
        )
        target = pdfium.PdfDocument.new()
        try:
            target.import_pages(self._doc._pdfium, [self.number])
            page = target[0]
            for set_box in (page.set_mediabox, page.set_cropbox, page.set_bleedbox, page.set_trimbox, page.set_artbox):
                set_box(*box)
            target.save(str(path))
        finally:
            target.close()

    # Parsing, once per page

    def _point(self, point: Sequence[float]) -> tuple[float, float]:
        return (point[0] + self._shift[0], point[1] + self._shift[1])

    def _box(self, item: dict) -> Rect:
        dx, dy = self._shift
        return Rect(item["x0"] + dx, item["top"] + dy, item["x1"] + dx, item["bottom"] + dy)

    def _subpath(self, item: dict, items: list[tuple], points: list[tuple[float, float]]) -> None:
        """Add one pdfminer path object's segments to items, and its points to points."""
        path = [(command[0], *(self._point(point) for point in command[1:])) for command in item.get("path") or []]
        if not path:  # no path recorded: use the box
            box = self._box(item)
            path = [("m", (box.x0, box.y0)), ("l", (box.x1, box.y0)), ("l", (box.x1, box.y1)), ("l", (box.x0, box.y1)), ("h",)]
        rect = _as_rect(path)
        if rect is not None:
            items.append(("re", rect))
            points.extend([(rect.x0, rect.y0), (rect.x1, rect.y1)])
            return
        current = start = None
        for command in path:
            op, args = command[0], command[1:]
            points.extend(args)
            if op == "m":
                current = start = args[0]
            elif op == "l" and current is not None:
                items.append(("l", current, args[0]))
                current = args[0]
            elif op in ("c", "v", "y") and current is not None:
                if op == "v":  # first control point is the current point
                    args = (current, args[0], args[1])
                elif op == "y":  # second control point is the end point
                    args = (args[0], args[1], args[1])
                items.append(("c", current, *args))
                current = args[-1]
            elif op == "h":
                current = start

    def _drawing(self, subpaths: list[dict]) -> Drawing:
        """One path from its subpath objects, which share a style."""
        items: list[tuple] = []
        points: list[tuple[float, float]] = []
        for subpath in subpaths:
            self._subpath(subpath, items, points)
        first = subpaths[0]
        xs, ys = [x for x, _ in points], [y for _, y in points]
        stroked, filled = bool(first.get("stroke")), bool(first.get("fill"))
        fill = _rgb(first.get("non_stroking_color")) if filled else None
        return Drawing(
            rect=Rect(min(xs), min(ys), max(xs), max(ys)) if points else self._box(first),
            items=items,
            stroke=_rgb(first.get("stroking_color")) if stroked else None,
            fill=fill,
            filled=filled and fill is not None,
            dashes=_dash_string(first.get("dash"), stroked),
        )

    def _parse(self) -> _Layout:
        if self._layout is None:
            chars: list[_Char] = []
            images: list[Rect] = []
            subpaths: list[tuple[int | None, dict]] = []  # (path number, object)
            for obj in _leaves(list(_layout(self._plumber))):
                item = self._plumber.process_object(obj)
                kind = item["object_type"]
                if kind == "char":
                    box = self._box(item)
                    upright = bool(item.get("upright", True))
                    # pdfminer's size is the box height, which on turned text is the advance, not the font size.
                    size = box.height if upright else box.width
                    chars.append(_Char(item["text"], box, size, item.get("fontname", ""), upright))
                elif kind == "image":
                    images.append(self._box(item))
                elif kind in ("line", "rect", "curve"):
                    subpaths.append((getattr(obj, "paper_analyzer_path", None), item))
            drawings: list[Drawing] = []
            group: list[dict] = []
            for index, (number, item) in enumerate(subpaths):
                group.append(item)
                following = subpaths[index + 1][0] if index + 1 < len(subpaths) else None
                if number is None or following != number:
                    drawings.append(self._drawing(group))
                    group = []
            self._layout = _Layout(chars, images, drawings, _group_lines(chars))
        return self._layout

    # Text

    def text(self) -> str:
        """All the page's text, a line at a time, in the PDF's order."""
        return "".join(line.text + "\n" for line in self._parse().lines)

    def text_blocks(self) -> list[TextItem]:
        """Text blocks: lines grouped into paragraphs."""
        return [
            TextItem(_bounds([char for line in block for char in line.chars]), "".join(line.text + "\n" for line in block))
            for block in _group_blocks(self._parse().lines)
        ]

    def text_lines(self) -> list[Rect]:
        """The box of each text line."""
        return [Rect(line.rect) for line in self._parse().lines]

    def words(self) -> list[TextItem]:
        """Words, split on whitespace and on wide gaps."""
        return [
            TextItem(_bounds(word), "".join(char.text for char in word)) for line in self._parse().lines for word in line.words
        ]

    def spans(self) -> list[Span]:
        """Runs of text in one font and size."""
        return [span for line in self._parse().lines for span in _spans(line)]

    # Images and drawings

    def has_images(self) -> bool:
        """True if the page draws any image."""
        return bool(self._parse().images)

    def image_rects(self) -> list[Rect]:
        """Where each image is drawn."""
        return [Rect(rect) for rect in self._parse().images]

    def drawing_rects(self) -> list[Rect]:
        """The box of each vector path."""
        return [Rect(drawing.rect) for drawing in self._parse().drawings]

    def drawings(self) -> list[Drawing]:
        """Every vector path with its segments, in drawing order."""
        return list(self._parse().drawings)

    def drawing_clusters(self, clip: Rect | None = None, tolerance: float = 3.0) -> list[Rect]:
        """Boxes around groups of vector paths within tolerance of each other, optionally only paths inside clip.

        Clusters no wider or taller than tolerance are left out. This follows PyMuPDF's cluster_drawings.
        """
        area = clip if clip is not None else self._rect
        boxes = [
            (rect.x0, rect.y0, rect.x1, rect.y1)
            for rect in (drawing.rect for drawing in self._parse().drawings)
            if rect.x0 >= area.x0 and rect.x1 <= area.x1 and rect.y0 >= area.y0 and rect.y1 <= area.y1
        ]

        def order(box: tuple[float, ...]) -> tuple[float, float]:
            return (box[3], box[0])

        def neighbours(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
            return not (
                a[2] < b[0] - tolerance or a[0] > b[2] + tolerance or a[3] < b[1] - tolerance or a[1] > b[3] + tolerance
            )

        pending = sorted(boxes, key=order)
        clusters: set[tuple[float, ...]] = set()
        while pending:
            cluster = pending[0]
            grown = True
            while grown:
                grown = False
                for index in range(len(pending) - 1, 0, -1):  # from back to front, as PyMuPDF does
                    if neighbours(pending[index], cluster):
                        other = pending.pop(index)
                        cluster = (
                            min(cluster[0], other[0]),
                            min(cluster[1], other[1]),
                            max(cluster[2], other[2]),
                            max(cluster[3], other[3]),
                        )
                        grown = True
            clusters.add(cluster)
            pending = sorted(set(pending[1:]), key=order)
        return [
            Rect(cluster)
            for cluster in sorted(clusters, key=order)
            if cluster[2] - cluster[0] > tolerance and cluster[3] - cluster[1] > tolerance
        ]
