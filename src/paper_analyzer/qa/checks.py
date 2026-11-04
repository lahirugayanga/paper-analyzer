"""QA checks: flag anything suspicious rather than silently fixing it."""

from __future__ import annotations

import re
from collections.abc import Sequence

from paper_analyzer.models import BBox, Caption, Equation, Figure, QAIssue, Table
from paper_analyzer.utils.coords import is_inside_page

_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
_REFERENCE_RE = re.compile(
    r"\b(?P<word>Figs?\.?|Figures?|FIGS?\.?|Tables?|TABLES?)\s*"
    r"(?P<numbers>[A-Z]?\d+[a-z]?(?:\s*(?:,|;|and|&|to|-|–|—)\s*[A-Z]?\d+[a-z]?)*|[IVXLC]+)\b"
)
_NUMBER_IN_LIST_RE = re.compile(r"[A-Z]?\d+")
_RANGE_RE = re.compile(r"([A-Z]?)(\d+)[a-z]?\s*(?:-|–|—|to)\s*\1(\d+)")
_MAX_RANGE = 100


def parse_number(number: str) -> tuple[str, int, str] | None:
    """Split "S12b" into series "S", value 12, suffix "b". Roman numerals go in the main series."""
    if re.fullmatch(r"[IVXLC]+", number):
        total = 0
        previous = 0
        for char in reversed(number):
            value = _ROMAN[char]
            total += value if value >= previous else -value
            previous = max(previous, value)
        return "", total, ""
    match = re.fullmatch(r"([A-Z]?)(\d+)([a-z]?)", number)
    if match is None:
        return None
    return match.group(1), int(match.group(2)), match.group(3)


def numbering_issues(captions: Sequence[Caption | None], prefix: str, name: str) -> list[QAIssue]:
    """Gaps, duplicates and out-of-order numbers, for captions in document order."""
    issues: list[QAIssue] = []
    series: dict[str, list[tuple[int, str]]] = {}
    for caption in captions:
        if caption is None or caption.number is None:
            continue
        parsed = parse_number(caption.number)
        if parsed is not None:
            series.setdefault(parsed[0], []).append((parsed[1], parsed[2]))

    for letter, entries in series.items():
        values = [value for value, _ in entries]
        seen: set[tuple[int, str]] = set()
        for entry in entries:
            if entry in seen:
                issues.append(
                    QAIssue(
                        severity="warning",
                        code=f"{prefix}_NUMBER_DUPLICATE",
                        message=f"{name} {letter}{entry[0]}{entry[1]} appears more than once",
                    )
                )
            seen.add(entry)
        missing = sorted(set(range(1, max(values) + 1)) - set(values))
        if missing:
            listed = ", ".join(f"{letter}{value}" for value in missing)
            issues.append(QAIssue(severity="warning", code=f"{prefix}_NUMBER_GAP", message=f"Missing {name} number(s): {listed}"))
        if any(later < earlier for earlier, later in zip(values, values[1:])):
            issues.append(
                QAIssue(
                    severity="warning",
                    code=f"{prefix}_NUMBER_ORDER",
                    message=f"{name} numbers are out of order: {', '.join(f'{letter}{v}' for v in values)}",
                )
            )
    return issues


def references_in_text(text: str) -> tuple[set[str], set[str]]:
    """Figure and table numbers mentioned in text. "Figs. 2-4" gives 2, 3 and 4."""
    figures: set[str] = set()
    tables: set[str] = set()
    for match in _REFERENCE_RE.finditer(text):
        target = tables if match["word"].lower().startswith("tab") else figures
        numbers = match["numbers"]
        if re.fullmatch(r"[IVXLC]+", numbers):
            target.add(numbers)
            continue
        for found in _NUMBER_IN_LIST_RE.findall(numbers):
            target.add(found)
        for series, first, last in _RANGE_RE.findall(numbers):
            if int(last) - int(first) < _MAX_RANGE:
                target.update(f"{series}{value}" for value in range(int(first), int(last) + 1))
    return figures, tables


def _base_number(number: str) -> str:
    return re.sub(r"[a-z]$", "", number)


def unreferenced_issues(figures: Sequence[Figure], tables: Sequence[Table], body_text: str) -> list[QAIssue]:
    figure_refs, table_refs = references_in_text(body_text)
    issues = []
    for items, refs, name in ((figures, figure_refs, "Figure"), (tables, table_refs, "Table")):
        for item in items:
            if item.caption and item.caption.number and _base_number(item.caption.number) not in refs:
                issues.append(
                    QAIssue(
                        severity="info",
                        code="CAPTION_NOT_REFERENCED",
                        message=f"{name} {item.caption.number} is never referenced in the body text",
                        ref=item.id,
                    )
                )
    return issues


def caption_issues(figures: Sequence[Figure], tables: Sequence[Table], orphans: Sequence[Caption]) -> list[QAIssue]:
    issues = []
    for item, name in [(figure, "Figure") for figure in figures] + [(table, "Table") for table in tables]:
        if item.caption is None:
            issues.append(
                QAIssue(severity="warning", code="CAPTION_MISSING", message=f"{name} {item.id} has no caption", ref=item.id)
            )
        elif item.caption.source == "regex":
            issues.append(
                QAIssue(
                    severity="info",
                    code="CAPTION_FROM_REGEX",
                    message=f"Caption of {item.id} was matched from a text block, not by layout: {item.caption.text[:60]}",
                    ref=item.id,
                )
            )
        elif item.caption.number is None:
            issues.append(
                QAIssue(
                    severity="info",
                    code="CAPTION_UNNUMBERED",
                    message=f"Caption of {item.id} has no recognisable number: {item.caption.text[:60]}",
                    ref=item.id,
                )
            )
        elif item.caption.label != name.lower():
            issues.append(
                QAIssue(
                    severity="warning",
                    code="CAPTION_LABEL_MISMATCH",
                    message=f"{item.id} is a {name.lower()} but its caption says {item.caption.label}: {item.caption.text[:60]}",
                    ref=item.id,
                )
            )
    for caption in orphans:
        issues.append(
            QAIssue(
                severity="warning",
                code="CAPTION_WITHOUT_ITEM",
                message=f"No {caption.label} found for caption: {caption.text[:80]}",
            )
        )
    return issues


def equation_issues(equations: Sequence[Equation]) -> list[QAIssue]:
    return [
        QAIssue(
            severity="warning",
            code="EQUATION_DOES_NOT_COMPILE",
            message=f"LaTeX does not compile: {equation.latex[:80]}",
            ref=equation.id,
        )
        for equation in equations
        if equation.compiles is False
    ]


def missed_figure_issues(pages_with_graphics: Sequence[int], figures: Sequence[Figure]) -> list[QAIssue]:
    with_figures = {figure.bbox.page for figure in figures}
    return [
        QAIssue(
            severity="warning",
            code="POSSIBLE_MISSED_FIGURE",
            message=f"Page {page + 1} has images or drawings but no figure was detected",
        )
        for page in pages_with_graphics
        if page not in with_figures
    ]


def is_valid_box(bbox: BBox, page_sizes: Sequence[tuple[float, float]]) -> bool:
    return bbox.page < len(page_sizes) and is_inside_page(bbox, *page_sizes[bbox.page])


def bbox_issues(boxes: Sequence[tuple[str, BBox]], page_sizes: Sequence[tuple[float, float]]) -> list[QAIssue]:
    """Boxes outside their page mean the engine's coordinates were not converted correctly."""
    issues = []
    for ref, bbox in boxes:
        if bbox.page >= len(page_sizes):
            issues.append(QAIssue(severity="error", code="BBOX_BAD_PAGE", message=f"Box on page {bbox.page + 1}, which does not exist", ref=ref))
            continue
        width, height = page_sizes[bbox.page]
        if not is_inside_page(bbox, width, height):
            issues.append(
                QAIssue(
                    severity="error",
                    code="BBOX_OUT_OF_PAGE",
                    message=f"Box ({bbox.x0:.0f}, {bbox.y0:.0f}, {bbox.x1:.0f}, {bbox.y1:.0f}) is outside page {bbox.page + 1} ({width:.0f} x {height:.0f})",
                    ref=ref,
                )
            )
    return issues
