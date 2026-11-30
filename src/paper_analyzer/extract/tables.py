"""Tables: PNG crop, the engine's HTML/Markdown, linked caption."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path


from paper_analyzer.config import FiguresConfig
from paper_analyzer.engines.base import RawBlock
from paper_analyzer.extract.figures.captions import TextBox, caption_from_engine, caption_from_text_box, nearest_caption
from paper_analyzer.extract.figures.crop import crop_png
from paper_analyzer.models import Table
from paper_analyzer.pdf import Document
from paper_analyzer.utils.naming import item_id


def extract_tables(
    blocks: list[RawBlock],
    doc: Document,
    out_dir: Path,
    config: FiguresConfig,
    text_boxes: Sequence[TextBox],
    used_captions: list[TextBox],
) -> tuple[list[Table], dict[str, str]]:
    """Returns the tables and a map from the engine's image link to our table image."""
    tables: list[Table] = []
    links: dict[str, str] = {}
    for block in blocks:
        if block.type != "table":
            continue
        table_id = item_id("table", len(tables) + 1)
        image_path = f"tables/{table_id}.png"
        crop_png(doc[block.page], block.bbox, out_dir / image_path, config.dpi, config.padding_pt)
        caption = caption_from_engine(block.captions, "table")
        if caption is None:
            match = nearest_caption(block.bbox, "table", [box for box in text_boxes if box not in used_captions])
            if match is not None:
                caption = caption_from_text_box(match)
                used_captions.append(match)
        tables.append(
            Table(id=table_id, bbox=block.bbox, image_path=image_path, html=block.html, markdown=block.markdown, caption=caption)
        )
        if block.image_ref:
            links[block.image_ref] = image_path
    return tables, links
