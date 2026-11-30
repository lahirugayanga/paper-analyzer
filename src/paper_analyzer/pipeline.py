"""process_pdf: one PDF, end to end. Output appears only when complete, so failures leave no partial folder."""

from __future__ import annotations

import datetime
import glob
import importlib.metadata
import json
import os
import shutil
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from loguru import logger

from paper_analyzer import pdf as pdf_access
from paper_analyzer.config import Settings
from paper_analyzer.engines.base import Engine, EngineError, RawBlock, RawResult
from paper_analyzer.engines.marker import MarkerEngine
from paper_analyzer.engines.mineru import MineruEngine
from paper_analyzer.extract.equations import check_latex, collect_equations
from paper_analyzer.extract.figures import captions as captions_module
from paper_analyzer.extract.figures import filters, locate, panels
from paper_analyzer.extract.figures.captions import TextBox
from paper_analyzer.extract.figures.crop import crop_png, page_png, render
from paper_analyzer.extract.figures.locate import FigureCandidate
from paper_analyzer.extract.figures.vector import export_vector
from paper_analyzer.extract.markdown import (
    INSIDE_FRACTION,
    MarkdownInputs,
    add_page_markers,
    fraction_inside,
    normalize,
    rewrite_markdown,
)
from paper_analyzer.extract.tables import extract_tables
from paper_analyzer.models import Caption, Document, Equation, Figure, Panel, QAIssue, Table
from paper_analyzer.qa import checks
from paper_analyzer.scanner import is_processed
from paper_analyzer.utils.debug import Overlay, render_overlays
from paper_analyzer.utils.hashing import sha256_file
from paper_analyzer.utils.naming import item_id, page_image_path


@dataclass
class ProcessResult:
    pdf: Path
    output_dir: Path
    status: Literal["done", "skipped", "failed"]
    seconds: float = 0.0
    document: Document | None = None
    error_path: Path | None = None


@dataclass
class FigureOutput:
    figures: list[Figure] = field(default_factory=list)
    refs: dict[str, str] = field(default_factory=dict)  # the engine's image link -> figure id
    dropped_refs: list[str] = field(default_factory=list)
    remove_texts: list[str] = field(default_factory=list)  # engine captions and labels to take out of the body
    used_captions: list[TextBox] = field(default_factory=list)


def get_engine(settings: Settings) -> Engine:
    name = settings.engine.name
    if name == "mineru":
        return MineruEngine(settings.engine)
    if name == "marker":
        return MarkerEngine()
    raise EngineError(f"Unknown engine: {name}")


def _tool_versions() -> dict[str, str | bool | None]:
    versions: dict[str, str | bool | None] = {}
    for package in ("mineru", "pypdfium2", "pdfplumber", "pdfminer.six", "opencv-python-headless", "torch"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    versions["cuda_available"] = _cuda_available() if versions["torch"] else None  # MinerU's ONNX route has no torch
    return versions


def _cuda_available() -> bool:
    import torch  # only reached when torch is installed; it is not a dependency of this project

    return bool(torch.cuda.is_available())


def _engine_text_boxes(blocks: list[RawBlock]) -> list[TextBox]:
    return [TextBox(block.text, block.bbox) for block in blocks if block.type == "text" and block.text]


def _link_figure_caption(candidate: FigureCandidate, boxes: list[TextBox], output: FigureOutput) -> Caption | None:
    caption = captions_module.caption_from_engine(candidate.captions, "figure")
    if caption is not None:
        return caption
    available = [box for box in boxes if box not in output.used_captions]
    match = captions_module.nearest_caption(candidate.bbox, "figure", available)
    if match is None:
        return None
    output.used_captions.append(match)
    return captions_module.caption_from_text_box(match)


def _letters_and_fragments(candidate: FigureCandidate, caption: Caption | None) -> dict[str, str | None]:
    """Panel letters with their text, from the figure caption or else from labels on the panels."""
    fragments: dict[str, str | None] = {}
    if caption is not None:
        fragments.update(captions_module.split_panel_fragments(caption.text))
    if not fragments:
        for label in candidate.panel_labels:
            letter = captions_module.panel_letter(label.text)
            if letter:
                text = label.text.split(")", 1)[-1].strip()
                fragments[letter] = text or None
    return dict(sorted(fragments.items()))


def _split_panels(
    page: pdf_access.Page,
    candidate: FigureCandidate,
    figure: Figure,
    out_dir: Path,
    settings: Settings,
    issues: list[QAIssue],
) -> None:
    fragments = _letters_and_fragments(candidate, figure.caption)
    letters = list(fragments)
    if len(letters) < 2:
        return
    split = panels.split_panels(page, candidate, figure.kind, letters)
    if split is None:
        issues.append(
            QAIssue(
                severity="info",
                code="PANELS_NOT_SPLIT",
                message=f"Caption names panels {', '.join(letters)} but no matching split was found",
                ref=figure.id,
            )
        )
        return
    if split.assumed_order:
        issues.append(
            QAIssue(
                severity="info",
                code="PANEL_ORDER_ASSUMED",
                message="Panel letters were assigned by reading order; no labels were found on the page",
                ref=figure.id,
            )
        )
    for letter, bbox in split.boxes.items():
        image_path = f"figures/{figure.id}_{letter}.png"
        # No padding: panels sit close together and the box already fits the ink.
        crop_png(page, bbox, out_dir / image_path, settings.figures.dpi, 0.0)
        figure.panels.append(Panel(letter=letter, bbox=bbox, image_path=image_path, caption_fragment=fragments[letter]))


def _extract_figures(raw: RawResult, doc: pdf_access.Document, out_dir: Path, settings: Settings, issues: list[QAIssue]) -> FigureOutput:
    config = settings.figures
    blocks = raw.blocks
    output = FigureOutput()

    candidates = locate.candidates_from_engine(blocks)
    fallback: list[FigureCandidate] = []
    for number, page in enumerate(doc):
        fallback.extend(locate.fallback_candidates(page, number, blocks, candidates + fallback, config.min_area_pt2))
    candidates = sorted(candidates + fallback, key=lambda item: item.bbox.page)  # stable: keeps reading order
    for candidate in candidates:
        page = doc[candidate.bbox.page]
        if locate.is_scanned_page(page):
            avoid = [b.bbox for b in blocks if b.page == candidate.bbox.page and b.type != "figure"]
            avoid += [c.bbox for c in candidate.captions if c.bbox]
            candidate.bbox = locate.expand_to_ink(page, candidate.bbox, avoid)

    text_boxes = _engine_text_boxes(blocks)
    for number, page in enumerate(doc):
        text_boxes.extend(locate.page_text_boxes(page, number))
    linked = [(candidate, _link_figure_caption(candidate, text_boxes, output)) for candidate in candidates]

    # Captions gathered in a list, away from their figures.
    unlinked = [index for index, (_, caption) in enumerate(linked) if caption is None]
    listed = [
        box
        for box in _engine_text_boxes(blocks)
        if captions_module.looks_like_caption(box.text)
        and (captions_module.parse_caption_label(box.text) or ("", ""))[0] == "figure"
        and box not in output.used_captions
    ]
    by_order = captions_module.link_by_order([candidates[index].bbox.page for index in unlinked], listed)
    inferred: set[int] = set()
    for position, box in by_order.items():
        index = unlinked[position]
        linked[index] = (linked[index][0], captions_module.caption_from_text_box(box))
        output.used_captions.append(box)
        inferred.add(index)

    hashes = [
        (candidate.bbox.page, filters.perceptual_hash(render(doc[candidate.bbox.page], candidate.bbox, filters.HASH_DPI)))
        for candidate in candidates
    ]
    repeated = filters.repeated_indices(hashes, config.repeat_hash_pages)

    for index, (candidate, caption) in enumerate(linked):
        output.remove_texts.extend(part.text for part in candidate.captions + candidate.panel_labels)
        if caption is not None and caption.source == "regex":
            output.remove_texts.append(caption.text)
        too_small = filters.is_too_small(candidate.bbox, config.min_area_pt2)
        if caption is None and (too_small or index in repeated):
            reason = "small" if too_small else "repeated on several pages"
            issues.append(
                QAIssue(
                    severity="info",
                    code="FIGURE_FILTERED",
                    message=f"Dropped an uncaptioned image on page {candidate.bbox.page + 1}: {reason}",
                    page_image=page_image_path(candidate.bbox.page),
                )
            )
            output.dropped_refs.extend(candidate.image_refs)
            continue

        page = doc[candidate.bbox.page]
        figure_id = item_id("fig", len(output.figures) + 1)
        kind = locate.classify_kind(page, candidate.bbox, locate.is_scanned_page(page))
        image_path = f"figures/{figure_id}.png"
        crop_png(page, candidate.bbox, out_dir / image_path, config.dpi, config.padding_pt)
        vector_path = None
        if kind in ("vector", "mixed"):
            vector_path = f"figures/{figure_id}.pdf"
            export_vector(page, candidate.bbox, out_dir / vector_path, config.padding_pt)
        figure = Figure(id=figure_id, bbox=candidate.bbox, kind=kind, image_path=image_path, vector_path=vector_path, caption=caption)
        if kind == "unknown":
            issues.append(QAIssue(severity="info", code="FIGURE_KIND_UNKNOWN", message="No image or drawing found inside the figure box", ref=figure_id))
        if index in inferred:
            issues.append(
                QAIssue(
                    severity="warning",
                    code="CAPTION_LINKED_BY_ORDER",
                    message=f"Captions are listed apart from the figures; matched by order, so check this: {caption.text[:60]}",
                    ref=figure_id,
                )
            )
        if candidate.source == "fallback":
            issues.append(QAIssue(severity="info", code="FIGURE_FROM_FALLBACK", message=f"The engine missed this figure on page {candidate.bbox.page + 1}; found from PDF drawings or images", ref=figure_id))
        if config.split_panels:
            _split_panels(page, candidate, figure, out_dir, settings, issues)
        output.figures.append(figure)
        output.refs.update(dict.fromkeys(candidate.image_refs, figure_id))
    return output


def _text_inside_figures(blocks: list[RawBlock], figures: list[Figure], issues: list[QAIssue]) -> list[str]:
    texts = []
    for block in blocks:
        if block.type not in ("text", "title") or not block.text:
            continue
        for figure in figures:
            if fraction_inside(block.bbox, figure.bbox) >= INSIDE_FRACTION:
                texts.append(block.text)
                issues.append(
                    QAIssue(
                        severity="info",
                        code="TEXT_INSIDE_FIGURE",
                        message=f"Removed text inside the figure from the body: {block.text[:60]}",
                        ref=figure.id,
                    )
                )
                break
    return texts


def _orphan_captions(blocks: list[RawBlock], figures: list[Figure], tables: list[Table]) -> list[Caption]:
    """Caption-like text blocks that did not end up on any figure or table."""
    linked = {normalize(item.caption.text) for item in [*figures, *tables] if item.caption}
    orphans = []
    for block in blocks:
        if block.type != "text" or not block.text or not captions_module.looks_like_caption(block.text):
            continue
        if normalize(block.text) not in linked:
            orphans.append(captions_module.caption_from_text_box(TextBox(block.text, block.bbox)))
    return orphans


def _text_items(blocks: list[RawBlock], figures: list[Figure], tables: list[Table]) -> list[tuple[str, int, str | None]]:
    """Extracted text to check for broken characters: (text, page, ref). Captions can come from the PDF's text layer."""
    items: list[tuple[str, int, str | None]] = [
        (item.caption.text, item.bbox.page, item.id) for item in [*figures, *tables] if item.caption
    ]
    items += [(block.text, block.page, None) for block in blocks if block.type in ("text", "title", "reference") and block.text]
    return items


def _link_page_images(issues: list[QAIssue], figures: list[Figure], tables: list[Table], equations: list[Equation], enabled: bool) -> None:
    """Point each QA issue at the page to check it against, so readers need no page arithmetic."""
    if not enabled:
        for issue in issues:
            issue.page_image = None
        return
    pages = {item.id: item.bbox.page for item in [*figures, *tables]}
    pages.update({equation.id: equation.page for equation in equations if equation.page is not None})
    for issue in issues:
        if issue.page_image is None and issue.ref in pages:
            issue.page_image = page_image_path(pages[issue.ref])


def _overlays(figures: list[Figure], tables: list[Table], blocks: list[RawBlock], equation_ids: dict[int, str]) -> list[Overlay]:
    overlays: list[Overlay] = []
    for figure in figures:
        overlays.append(Overlay(figure.bbox, f"{figure.id} ({figure.kind})", "figure"))
        overlays.extend(Overlay(panel.bbox, panel.letter, "panel") for panel in figure.panels)
        if figure.caption and figure.caption.bbox:
            overlays.append(Overlay(figure.caption.bbox, f"caption {figure.id}", "caption"))
    for table in tables:
        overlays.append(Overlay(table.bbox, table.id, "table"))
        if table.caption and table.caption.bbox:
            overlays.append(Overlay(table.caption.bbox, f"caption {table.id}", "caption"))
    for index, block in enumerate(blocks):
        if index in equation_ids:
            overlays.append(Overlay(block.bbox, equation_ids[index], "equation"))
    return overlays


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _dump(items: list) -> list[dict]:
    return [item.model_dump() for item in items]


def _run(pdf: Path, out_dir: Path, name: str, sha256: str, settings: Settings) -> Document:
    timings: dict[str, float] = {}
    started = time.monotonic()

    def lap(stage: str) -> None:
        nonlocal started
        now = time.monotonic()
        timings[stage] = round(now - started, 2)
        started = now

    raw = get_engine(settings).convert(pdf, out_dir / "engine_raw")
    logger.info("{}: engine device {}", pdf.name, raw.device)
    lap("engine")

    issues = [QAIssue(severity="info", code="ENGINE_NOTE", message=note) for note in raw.notes]
    with pdf_access.open_pdf(pdf) as doc:
        page_sizes = [(page.rect.width, page.rect.height) for page in doc]
        boxes = [(block.type, block.bbox) for block in raw.blocks]
        boxes += [("caption", c.bbox) for block in raw.blocks for c in block.captions if c.bbox]
        issues.extend(checks.bbox_issues(boxes, page_sizes))
        # Bad boxes are reported above. Work on the rest, so the output is still usable.
        blocks = [block for block in raw.blocks if block.page < len(page_sizes) and checks.is_valid_box(block.bbox, page_sizes)]
        raw = raw.model_copy(update={"blocks": blocks})

        figure_output = _extract_figures(raw, doc, out_dir, settings, issues)
        figures = figure_output.figures
        lap("figures")

        text_boxes = _engine_text_boxes(blocks)
        tables, table_links = extract_tables(blocks, doc, out_dir, settings.figures, text_boxes, figure_output.used_captions)
        lap("tables")

        equations = collect_equations(blocks, doc, out_dir, settings.equations)
        if settings.equations.check_latex:
            check_latex(equations)
        lap("equations")

        if settings.pages.save_images:
            for number, page in enumerate(doc):
                page_png(page, out_dir / page_image_path(number), settings.pages.dpi)
            lap("page_images")

        remove_texts = figure_output.remove_texts + _text_inside_figures(blocks, figures, issues)
        markdown, unplaced = rewrite_markdown(
            raw.markdown,
            MarkdownInputs(
                figures=figures,
                figure_refs=figure_output.refs,
                other_links=table_links,
                dropped_refs=figure_output.dropped_refs,
                remove_texts=remove_texts,
            ),
        )
        for figure_id in unplaced:
            issues.append(QAIssue(severity="info", code="FIGURE_NOT_PLACED", message="No position in the text; listed at the end of the Markdown", ref=figure_id))
        if settings.pages.save_images:
            markdown = add_page_markers(markdown, blocks, figures)
        markdown_path = f"{name}.md"
        (out_dir / markdown_path).write_text(markdown, encoding="utf-8")
        lap("markdown")

        issues.extend(checks.numbering_issues([figure.caption for figure in figures], "FIG", "Figure"))
        issues.extend(checks.numbering_issues([table.caption for table in tables], "TABLE", "Table"))
        issues.extend(checks.caption_issues(figures, tables, _orphan_captions(blocks, figures, tables)))
        linked_captions = {normalize(item.caption.text) for item in [*figures, *tables] if item.caption}
        body = "\n".join(block.text or "" for block in blocks if block.type == "text" and normalize(block.text or "") not in linked_captions)
        issues.extend(checks.unreferenced_issues(figures, tables, body))
        issues.extend(checks.equation_issues(equations))
        page_words = {number: checks.text_words(page.text()) for number, page in enumerate(doc) if not locate.is_scanned_page(page)}
        issues.extend(checks.equation_symbol_issues(equations, page_words))
        issues.extend(checks.garbled_text_issues(_text_items(blocks, figures, tables)))
        graphics = [
            number
            for number, page in enumerate(doc)
            if locate.has_unexplained_graphics(page, number, blocks, settings.figures.min_area_pt2)
        ]
        issues.extend(checks.missed_figure_issues(graphics, figures))
        _link_page_images(issues, figures, tables, equations, settings.pages.save_images)
        lap("qa")

        if settings.debug:
            equation_blocks = [index for index, block in enumerate(blocks) if block.type == "equation" and block.latex]
            display_ids = [equation.id for equation in equations if equation.display]
            render_overlays(pdf, _overlays(figures, tables, blocks, dict(zip(equation_blocks, display_ids))), out_dir / "pages")
            lap("debug")

    if settings.analysis.enabled:
        from paper_analyzer.analyze import summarize, vision

        issues.extend(vision.describe_figures(figures, out_dir, settings.analysis))
        issues.extend(summarize.summarize_markdown(out_dir / markdown_path, out_dir / "analysis.md", settings.analysis))
        lap("analysis")

    _write_json(out_dir / "figures" / "figures.json", _dump(figures))
    _write_json(out_dir / "tables" / "tables.json", _dump(tables))
    _write_json(out_dir / "equations" / "equations.json", _dump(equations))
    _write_json(out_dir / "qa_report.json", _dump(issues))
    timings["total"] = round(sum(timings.values()), 2)
    _write_json(
        out_dir / "metadata.json",
        {
            "source": str(pdf),
            "sha256": sha256,
            "pages": len(page_sizes),
            "engine": raw.engine,
            "engine_version": raw.engine_version,
            "backend": raw.backend,
            "device": raw.device,
            "tool_versions": _tool_versions(),
            "timings_seconds": timings,
            "processed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        },
    )
    return Document(
        source=str(pdf),
        sha256=sha256,
        pages=len(page_sizes),
        markdown_path=markdown_path,
        figures=figures,
        tables=tables,
        equations=equations,
        qa=issues,
    )


def _write_error(output_dir: Path, pdf: Path, exc: Exception) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "error.json"
    _write_json(
        path,
        {
            "source": str(pdf),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "failed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        },
    )
    return path


def _remove_partial(output_dir: Path) -> None:
    pattern = str(output_dir.parent / f".{glob.escape(output_dir.name)}.partial-*")
    for stale in glob.glob(pattern):
        shutil.rmtree(stale, ignore_errors=True)


def process_pdf(pdf: Path, output_dir: Path, settings: Settings, force: bool = False) -> ProcessResult:
    """Process one PDF into output_dir. An exception gives a "failed" result, and error.json; never a raise.

    KeyboardInterrupt is the exception: it removes the partial output and propagates.
    """
    started = time.monotonic()

    def elapsed() -> float:
        return time.monotonic() - started

    partial = output_dir.parent / f".{output_dir.name}.partial-{os.getpid()}"
    try:
        sha256 = sha256_file(pdf)
        if not force and is_processed(output_dir, sha256):
            return ProcessResult(pdf, output_dir, "skipped", elapsed())
        _remove_partial(output_dir)
        partial.mkdir(parents=True)
        document = _run(pdf, partial, output_dir.name, sha256, settings)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        os.replace(partial, output_dir)
        return ProcessResult(pdf, output_dir, "done", elapsed(), document=document)
    except KeyboardInterrupt:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    except Exception as exc:  # one bad PDF must never stop a batch
        logger.exception("Failed to process {}", pdf)
        shutil.rmtree(partial, ignore_errors=True)
        return ProcessResult(pdf, output_dir, "failed", elapsed(), error_path=_write_error(output_dir, pdf, exc))
