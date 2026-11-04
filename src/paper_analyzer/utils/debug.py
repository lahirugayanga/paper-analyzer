"""Page renders with coloured bbox overlays, the main tool for checking bbox correctness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from paper_analyzer.models import BBox

COLORS = {
    "figure": (220, 30, 30),
    "table": (30, 110, 220),
    "equation": (20, 160, 60),
    "caption": (230, 130, 0),
    "panel": (170, 40, 200),
    "other": (130, 130, 130),
}
_DEBUG_DPI = 110


@dataclass
class Overlay:
    bbox: BBox
    label: str
    kind: str


def render_overlays(pdf: Path, overlays: list[Overlay], out_dir: Path, dpi: int = _DEBUG_DPI) -> None:
    """Write pages/page_XXX.png for every page, with each overlay drawn and labelled."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = dpi / 72
    with pymupdf.open(pdf) as doc:
        for number, page in enumerate(doc):
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            draw = ImageDraw.Draw(image)
            for item in overlays:
                if item.bbox.page != number:
                    continue
                color = COLORS.get(item.kind, COLORS["other"])
                x0, y0 = item.bbox.x0 * scale, item.bbox.y0 * scale
                x1, y1 = item.bbox.x1 * scale, item.bbox.y1 * scale
                draw.rectangle((x0, y0, x1, y1), outline=color, width=2)
                text_box = draw.textbbox((x0 + 2, y0 + 1), item.label)
                draw.rectangle(text_box, fill=color)
                draw.text((x0 + 2, y0 + 1), item.label, fill=(255, 255, 255))
            image.save(out_dir / f"page_{number:03d}.png")
