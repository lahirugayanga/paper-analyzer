"""Recover plot data from vector figures. Run by the extract-data command only, never automatically."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from paper_analyzer.models import BBox, Figure
from paper_analyzer.utils.coords import to_rect, unrotated_to_displayed

_NUMBER_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_MINUS_SIGNS = str.maketrans({"−": "-", "–": "-", "—": "-", "−": "-"})
_LABEL_MARGIN_PT = 30.0
_ROW_TOLERANCE_PT = 3.0
_MIN_LABELS = 2
_TICK_MAX_PT = 9.0
_TICK_REACH_PT = 8.0
_EXPONENT_SCALE = 0.85  # a superscript is at most this size relative to the "10" before it
_ENDPOINT_TOLERANCE_PT = 0.1
_MARKER_MAX_PT = 9.0
_BEZIER_STEPS = 8
_RESIDUAL_WARNING = 0.02  # of the axis range
_MINUS_MIN_GAP_PT = 1.5
_MINUS_CHECK_DPI = 300
_INK_LEVEL = 128


class PlotDataError(Exception):
    pass


@dataclass
class Label:
    value: float
    x: float  # center
    y: float  # center


@dataclass
class AxisFit:
    scale: str  # "linear" or "log"
    slope: float
    intercept: float
    residual: float  # RMS error as a fraction of the labelled range
    points: list[tuple[float, float]]  # (position_pt, value)
    tick_marks_used: bool

    def to_data(self, position: float) -> float:
        value = self.slope * position + self.intercept
        return 10.0**value if self.scale == "log" else value


@dataclass
class Segment:
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def is_axis_aligned(self) -> bool:
        return abs(self.x0 - self.x1) < 0.01 or abs(self.y0 - self.y1) < 0.01

    @property
    def length(self) -> float:
        return float(np.hypot(self.x1 - self.x0, self.y1 - self.y0))


@dataclass
class DrawnPath:
    color: tuple[float, ...] | None
    dashes: str
    filled: bool
    polylines: list[list[tuple[float, float]]] = field(default_factory=list)
    rect: pymupdf.Rect = field(default_factory=pymupdf.Rect)


def parse_label(text: str) -> float | None:
    cleaned = text.translate(_MINUS_SIGNS).strip()
    return float(cleaned) if _NUMBER_RE.match(cleaned) else None


def numeric_labels(page: pymupdf.Page, region: pymupdf.Rect) -> list[Label]:
    """Numbers on the page within region, in displayed coordinates. "10" with a superscript is a power."""
    spans = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                box = unrotated_to_displayed(pymupdf.Rect(span["bbox"]), page)
                if region.intersects(box) and span["text"].strip():
                    spans.append((span["text"].strip(), box, span["size"]))
    # Find the "10" + superscript pairs first: the superscript may come first in the page's text order.
    exponents: dict[int, int] = {}
    for index, (text, box, size) in enumerate(spans):
        if text != "10":
            continue
        for other, (exponent, other_box, other_size) in enumerate(spans):
            if (
                other != index
                and parse_label(exponent) is not None
                and other_size <= _EXPONENT_SCALE * size
                and abs(other_box.x0 - box.x1) < size
                and other_box.y0 < (box.y0 + box.y1) / 2
            ):
                exponents[index] = other
                break

    labels: list[Label] = []
    superscripts = set(exponents.values())
    for index, (text, box, _) in enumerate(spans):
        value = parse_label(text)
        if value is None or index in superscripts:
            continue
        center_x = (box.x0 + box.x1) / 2
        if index in exponents:
            exponent, exponent_box, _ = spans[exponents[index]]
            power = parse_label(exponent)
            if power > 0 and _has_drawn_minus(page, box, exponent_box):
                power = -power
            value = 10.0**power
            center_x = (box.x0 + exponent_box.x1) / 2
        labels.append(Label(value, center_x, (box.y0 + box.y1) / 2))
    return labels


def _has_drawn_minus(page: pymupdf.Page, base: pymupdf.Rect, exponent: pymupdf.Rect) -> bool:
    """Matplotlib's mathtext draws the minus of 10^-4 as a path, so it is missing from the text.

    It shows as ink in the gap between the base and the exponent.
    """
    gap = pymupdf.Rect(base.x1, exponent.y0, exponent.x0, exponent.y1)
    if gap.width < _MINUS_MIN_GAP_PT or gap.height <= 0:
        return False
    pix = page.get_pixmap(clip=gap, dpi=_MINUS_CHECK_DPI, colorspace=pymupdf.csGRAY, alpha=False)
    return min(pix.samples, default=255) < _INK_LEVEL


def _bezier(p0, p1, p2, p3) -> list[tuple[float, float]]:
    points = []
    for step in range(1, _BEZIER_STEPS + 1):
        t = step / _BEZIER_STEPS
        u = 1 - t
        x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        points.append((x, y))
    return points


def _paths_in(page: pymupdf.Page, region: pymupdf.Rect) -> list[DrawnPath]:
    """Drawing paths inside region, displayed coordinates, as polylines."""

    def point(value: pymupdf.Point) -> tuple[float, float]:
        moved = value * page.rotation_matrix if page.rotation else value
        return (moved.x, moved.y)

    paths = []
    for drawing in page.get_drawings():
        rect = unrotated_to_displayed(pymupdf.Rect(drawing["rect"]), page)
        if not region.intersects(rect):
            continue
        polylines: list[list[tuple[float, float]]] = []
        current: list[tuple[float, float]] = []

        def add(start: tuple[float, float], rest: list[tuple[float, float]]) -> None:
            nonlocal current
            if current and np.hypot(current[-1][0] - start[0], current[-1][1] - start[1]) <= _ENDPOINT_TOLERANCE_PT:
                current.extend(rest)
            else:
                if current:
                    polylines.append(current)
                current = [start, *rest]

        for item in drawing["items"]:
            kind = item[0]
            if kind == "l":
                add(point(item[1]), [point(item[2])])
            elif kind == "c":
                p0, p1, p2, p3 = (point(item[i]) for i in range(1, 5))
                add(p0, _bezier(p0, p1, p2, p3))
            elif kind == "re":
                box = unrotated_to_displayed(pymupdf.Rect(item[1]), page)
                corners = [(box.x0, box.y0), (box.x1, box.y0), (box.x1, box.y1), (box.x0, box.y1), (box.x0, box.y0)]
                add(corners[0], corners[1:])
        if current:
            polylines.append(current)
        filled = drawing.get("fill") is not None and "f" in (drawing.get("type") or "")
        color = drawing.get("color") or drawing.get("fill")
        paths.append(DrawnPath(color=tuple(color) if color else None, dashes=drawing.get("dashes") or "", filled=filled, polylines=polylines, rect=rect))
    return paths


def _short_ticks(paths: list[DrawnPath]) -> list[Segment]:
    ticks = []
    for path in paths:
        for line in path.polylines:
            for start, end in zip(line, line[1:]):
                segment = Segment(start[0], start[1], end[0], end[1])
                if segment.is_axis_aligned and 0 < segment.length <= _TICK_MAX_PT:
                    ticks.append(segment)
    return ticks


def _cluster(labels: list[Label], key: str) -> list[list[Label]]:
    """Group labels sharing a row (key "y") or a column (key "x")."""
    groups: list[list[Label]] = []
    for label in sorted(labels, key=lambda item: getattr(item, key)):
        if groups and abs(getattr(groups[-1][-1], key) - getattr(label, key)) <= _ROW_TOLERANCE_PT:
            groups[-1].append(label)
        else:
            groups.append([label])
    return groups


def fit_axis(positions: list[float], values: list[float], tick_marks_used: bool = True) -> AxisFit:
    """Fit position -> value, linear or log, whichever matches the labels better."""
    points = list(zip(positions, values))
    x = np.array(positions, dtype=float)
    y = np.array(values, dtype=float)
    if len(set(positions)) < 2 or len(set(values)) < 2:
        raise PlotDataError("Axis labels do not give two distinct calibration points")
    slope, intercept = np.polyfit(x, y, 1)
    span = float(y.max() - y.min())
    residual = float(np.sqrt(np.mean((slope * x + intercept - y) ** 2))) / span
    best = AxisFit("linear", float(slope), float(intercept), residual, points, tick_marks_used)
    if (y > 0).all() and y.max() / y.min() >= 10:
        log_y = np.log10(y)
        log_slope, log_intercept = np.polyfit(x, log_y, 1)
        log_span = float(log_y.max() - log_y.min())
        log_residual = float(np.sqrt(np.mean((log_slope * x + log_intercept - log_y) ** 2))) / log_span
        if log_residual < residual:
            best = AxisFit("log", float(log_slope), float(log_intercept), log_residual, points, tick_marks_used)
    return best


def _calibrate(labels: list[Label], ticks: list[Segment], axis: str) -> AxisFit:
    """axis "x" matches labels to vertical tick marks, axis "y" to horizontal ones."""
    positions = []
    hits = 0
    for label in labels:
        position = label.x if axis == "x" else label.y
        along = [
            (segment.x0 if axis == "x" else segment.y0)
            for segment in ticks
            if (abs(segment.x0 - segment.x1) < 0.01 if axis == "x" else abs(segment.y0 - segment.y1) < 0.01)
        ]
        near = [value for value in along if abs(value - position) <= _TICK_REACH_PT]
        if near:
            position = min(near, key=lambda value: abs(value - position))
            hits += 1
        positions.append(position)
    return fit_axis(positions, [label.value for label in labels], hits == len(labels))


@dataclass
class Axes:
    x: AxisFit
    y: AxisFit
    region: pymupdf.Rect


def find_axes(labels: list[Label], ticks: list[Segment]) -> list[Axes]:
    """Pair rows of x labels with the columns of y labels above and to the left of them."""
    rows = [group for group in _cluster(labels, "y") if len(group) >= _MIN_LABELS]
    columns = []
    for group in _cluster(labels, "x"):
        spread = max(label.y for label in group) - min(label.y for label in group)
        if len(group) >= _MIN_LABELS and spread > 2 * _ROW_TOLERANCE_PT:
            columns.append(group)
    in_column = {id(label) for group in columns for label in group}
    rows = [row for row in rows if sum(id(label) in in_column for label in row) <= 1]

    axes = []
    columns.sort(key=lambda group: min(label.x for label in group))
    for index, column in enumerate(columns):
        top = min(label.y for label in column)
        bottom = max(label.y for label in column)
        left = max(label.x for label in column)
        # Side-by-side plots share a row of x labels: this plot's labels stop at the next y axis.
        overlapping = [
            other
            for other in columns[index + 1 :]
            if min(label.y for label in other) <= bottom and max(label.y for label in other) >= top
        ]
        right = min((min(label.x for label in other) for other in overlapping), default=float("inf"))
        # This column's x axis is the first row at or below its lowest label, to its right.
        candidates = [
            row
            for row in rows
            if min(label.y for label in row) >= bottom - _ROW_TOLERANCE_PT and max(label.x for label in row) > left
        ]
        if not candidates:
            continue
        row = min(candidates, key=lambda item: min(label.y for label in item))
        row_labels = [label for label in row if left - _ROW_TOLERANCE_PT < label.x < right]
        if len(row_labels) < _MIN_LABELS:
            continue
        region = pymupdf.Rect(left, top, max(label.x for label in row_labels), row_labels[0].y)
        axes.append(Axes(_calibrate(row_labels, ticks, "x"), _calibrate(column, ticks, "y"), region))
    return axes


def _is_furniture(path: DrawnPath) -> bool:
    """Axis frames, grid lines and ticks: straight, axis-aligned, nothing like a data curve."""
    if path.color is None and not path.filled:
        return True
    for line in path.polylines:
        for start, end in zip(line, line[1:]):
            if not Segment(start[0], start[1], end[0], end[1]).is_axis_aligned:
                return False
    return True


def _is_marker(path: DrawnPath) -> bool:
    small = 0 < path.rect.width <= _MARKER_MAX_PT and path.rect.height <= _MARKER_MAX_PT
    is_single_stroke = sum(len(line) for line in path.polylines) <= 2  # a tick mark
    return small and not is_single_stroke


def axis_direction_warning(fit: AxisFit, axis: str) -> str | None:
    """Axes almost always grow rightward and upward. If not, suspect a misread label (a lost minus sign)."""
    grows_with_position = fit.slope > 0
    if axis == "x" and not grows_with_position:
        return "x values decrease to the right; check the labels"
    if axis == "y" and grows_with_position:  # position is measured downward
        return "y values decrease upward; check the labels"
    return None


def _hex_color(color: tuple[float, ...] | None) -> str:
    if color is None:
        return "none"
    channels = list(color) * 3 if len(color) == 1 else list(color)[:3]
    return "".join(f"{round(max(0.0, min(1.0, channel)) * 255):02x}" for channel in channels)


def _dash_name(dashes: str) -> str:
    pattern = dashes.split("]")[0].strip("[ ")
    return "solid" if not pattern else "dash_" + re.sub(r"[^0-9.]+", "_", pattern).strip("_")


def _stitch(polylines: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """Join polylines whose ends meet, including across separate paths."""
    pending = [list(line) for line in polylines if len(line) >= 2]
    stitched: list[list[tuple[float, float]]] = []
    while pending:
        current = pending.pop(0)
        joined = True
        while joined:
            joined = False
            for index, other in enumerate(pending):
                if np.hypot(current[-1][0] - other[0][0], current[-1][1] - other[0][1]) <= _ENDPOINT_TOLERANCE_PT:
                    current.extend(other[1:])
                    pending.pop(index)
                    joined = True
                    break
        stitched.append(current)
    return stitched


def _collect_series(paths: list[DrawnPath], region: pymupdf.Rect) -> dict[str, list[list[tuple[float, float]]]]:
    """Group paths in the plot area by colour and dash. Each value is a list of polylines."""
    area = region + (-1, -1, 1, 1)
    series: dict[str, list[list[tuple[float, float]]]] = {}
    for path in paths:
        center = (path.rect.tl + path.rect.br) / 2
        if not area.contains(center):
            continue
        if _is_marker(path):
            name = f"markers_{_hex_color(path.color)}"
            series.setdefault(name, []).append([(center.x, center.y)])
        elif not _is_furniture(path):
            name = f"line_{_hex_color(path.color)}_{_dash_name(path.dashes)}"
            series.setdefault(name, []).extend(path.polylines)
    return {
        name: (lines if name.startswith("markers_") else _stitch(lines))
        for name, lines in series.items()
    }


def _axis_json(fit: AxisFit) -> dict:
    return {
        "scale": fit.scale,
        "slope": fit.slope,
        "intercept": fit.intercept,
        "residual": fit.residual,
        "tick_marks_used": fit.tick_marks_used,
        "points": [{"position_pt": position, "value": value} for position, value in fit.points],
    }


def extract_plot_data(paper_dir: Path, fig_id: str) -> Path:
    """Write figures/<fig_id>_data/<series>.csv and calibration.json. Returns that folder."""
    figures = [Figure.model_validate(item) for item in json.loads((paper_dir / "figures" / "figures.json").read_text(encoding="utf-8"))]
    figure = next((item for item in figures if item.id == fig_id), None)
    if figure is None:
        known = ", ".join(item.id for item in figures) or "none"
        raise PlotDataError(f"No figure {fig_id} in {paper_dir.name}. Figures: {known}")

    metadata = json.loads((paper_dir / "metadata.json").read_text(encoding="utf-8"))
    source = Path(metadata["source"])
    if not source.is_file():
        raise PlotDataError(f"The source PDF is no longer at {source}")
    if figure.kind in ("raster", "scanned"):
        raise PlotDataError(f"{fig_id} is {figure.kind}: the plot area is rasterized, so there are no paths to extract")

    with pymupdf.open(source) as doc:
        page = doc[figure.bbox.page]
        bbox: BBox = figure.bbox
        region = to_rect(bbox) + (-_LABEL_MARGIN_PT, -_LABEL_MARGIN_PT, _LABEL_MARGIN_PT, _LABEL_MARGIN_PT)
        paths = _paths_in(page, to_rect(bbox))
        if not paths:
            raise PlotDataError(f"{fig_id} has no drawing paths: the plot area is rasterized")
        labels = numeric_labels(page, region & page.rect)
        axes = find_axes(labels, _short_ticks(paths))
        if not axes:
            raise PlotDataError(f"{fig_id}: could not find numeric x and y axis labels to calibrate from")

        out_dir = paper_dir / "figures" / f"{fig_id}_data"
        out_dir.mkdir(parents=True, exist_ok=True)
        calibration: dict = {"figure": fig_id, "axes": [], "warnings": []}
        for number, ax in enumerate(axes, 1):
            prefix = "" if len(axes) == 1 else f"ax{number}_"
            series = _collect_series(paths, ax.region)
            written = []
            for name, lines in series.items():
                filename = f"{prefix}{name}.csv"
                with (out_dir / filename).open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["x", "y", "segment"])
                    for segment, line in enumerate(lines):
                        for x, y in line:
                            writer.writerow([f"{ax.x.to_data(x):.8g}", f"{ax.y.to_data(y):.8g}", segment])
                written.append(filename)
            calibration["axes"].append({"x": _axis_json(ax.x), "y": _axis_json(ax.y), "series": written})
            for axis_name, fit in (("x", ax.x), ("y", ax.y)):
                if fit.residual > _RESIDUAL_WARNING:
                    calibration["warnings"].append(f"Axes {number} {axis_name}: poor fit to its labels (residual {fit.residual:.1%})")
                if not fit.tick_marks_used:
                    calibration["warnings"].append(f"Axes {number} {axis_name}: some labels had no tick mark; used label centers")
                direction = axis_direction_warning(fit, axis_name)
                if direction:
                    calibration["warnings"].append(f"Axes {number}: {direction}")
            if not series:
                calibration["warnings"].append(f"Axes {number}: no data paths found")
        (out_dir / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n", encoding="utf-8")
    return out_dir
