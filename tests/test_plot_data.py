import csv
import json

import numpy as np
import pymupdf
import pytest

from paper_analyzer.extract.figures.plot_data import (
    PlotDataError,
    axis_direction_warning,
    extract_plot_data,
    fit_axis,
    parse_label,
)
from paper_analyzer.models import BBox, Figure

X0, X1, Y_TOP, Y_BOTTOM = 100.0, 400.0, 100.0, 300.0


def to_x(value, lo=0.0, hi=10.0):
    return X0 + (value - lo) / (hi - lo) * (X1 - X0)


def linear_y(value, lo=0.0, hi=100.0):
    return Y_BOTTOM - (value - lo) / (hi - lo) * (Y_BOTTOM - Y_TOP)


def log_y(value, lo=1.0, hi=1000.0):
    return Y_BOTTOM - (np.log10(value) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)) * (Y_BOTTOM - Y_TOP)


def draw_plot(page, y_map, y_ticks, y_labels, curves):
    frame = page.new_shape()
    frame.draw_rect(pymupdf.Rect(X0, Y_TOP, X1, Y_BOTTOM))
    frame.finish(color=(0, 0, 0))
    frame.commit()
    ticks = page.new_shape()
    for value in (0, 2, 4, 6, 8, 10):
        x = to_x(value)
        ticks.draw_line((x, Y_BOTTOM), (x, Y_BOTTOM + 4))
    for value in y_ticks:
        y = y_map(value)
        ticks.draw_line((X0 - 4, y), (X0, y))
    ticks.finish(color=(0, 0, 0))
    ticks.commit()
    for value in (0, 2, 4, 6, 8, 10):
        text = str(value)
        width = pymupdf.get_text_length(text, fontsize=8)
        page.insert_text((to_x(value) - width / 2, Y_BOTTOM + 14), text, fontsize=8)
    for value, label in zip(y_ticks, y_labels):
        width = pymupdf.get_text_length(label, fontsize=8)
        page.insert_text((X0 - 6 - width, y_map(value) + 3), label, fontsize=8)
    for color, dashes, function in curves:
        shape = page.new_shape()
        xs = np.linspace(0.5, 9.5, 40)
        points = [(to_x(x), y_map(function(x))) for x in xs]
        shape.draw_polyline(points)
        shape.finish(color=color, dashes=dashes, closePath=False)
        shape.commit()


def make_paper(tmp_path, draw, kind="vector"):
    pdf = tmp_path / "paper.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    draw(page)
    doc.save(pdf)
    paper = tmp_path / "out"
    (paper / "figures").mkdir(parents=True)
    figure = Figure(
        id="fig_0001",
        bbox=BBox(page=0, x0=70, y0=90, x1=410, y1=320),
        kind=kind,
        image_path="figures/fig_0001.png",
        vector_path=None,
        caption=None,
    )
    (paper / "figures" / "figures.json").write_text(json.dumps([figure.model_dump()]))
    (paper / "metadata.json").write_text(json.dumps({"source": str(pdf), "sha256": "x"}))
    return paper


def read_series(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    return np.array([float(r["x"]) for r in rows]), np.array([float(r["y"]) for r in rows])


def test_linear_plot_round_trip_with_two_series(tmp_path):
    def blue(x):
        return 5 * x + 20

    def red(x):
        return 80 - 6 * x

    paper = make_paper(
        tmp_path,
        lambda page: draw_plot(
            page,
            linear_y,
            [0, 25, 50, 75, 100],
            ["0", "25", "50", "75", "100"],
            [((0, 0, 1), None, blue), ((1, 0, 0), "[3 3] 0", red)],
        ),
    )
    out = extract_plot_data(paper, "fig_0001")
    assert out == paper / "figures" / "fig_0001_data"

    calibration = json.loads((out / "calibration.json").read_text())
    axes = calibration["axes"][0]
    assert axes["x"]["scale"] == "linear"
    assert axes["y"]["scale"] == "linear"
    assert axes["x"]["tick_marks_used"] and axes["y"]["tick_marks_used"]
    assert sorted(axes["series"]) == ["line_0000ff_solid.csv", "line_ff0000_dash_3_3.csv"]

    x, y = read_series(out / "line_0000ff_solid.csv")
    assert len(x) == 40
    assert x.min() == pytest.approx(0.5, abs=0.03)
    assert y == pytest.approx(blue(x), abs=0.4)
    x, y = read_series(out / "line_ff0000_dash_3_3.csv")
    assert y == pytest.approx(red(x), abs=0.4)


def test_log_axis_round_trip(tmp_path):
    def curve(x):
        return 10 ** (0.2 + 0.25 * x)

    paper = make_paper(
        tmp_path,
        lambda page: draw_plot(page, log_y, [1, 10, 100, 1000], ["1", "10", "100", "1000"], [((0, 0.5, 0), None, curve)]),
    )
    out = extract_plot_data(paper, "fig_0001")
    assert json.loads((out / "calibration.json").read_text())["axes"][0]["y"]["scale"] == "log"
    x, y = read_series(out / "line_008000_solid.csv")
    assert np.log10(y) == pytest.approx(np.log10(curve(x)), abs=0.02)


def test_lowest_y_label_just_above_the_x_labels_stays_in_its_column(tmp_path):
    # From the vector fixture: small labels, the lowest y label 2.5 pt above the row of x labels.
    def draw(page):
        frame = page.new_shape()
        frame.draw_rect(pymupdf.Rect(100, 100, 400, 300))
        frame.finish(color=(0, 0, 0))
        frame.commit()
        for value, y in ((0.2, 300), (0.4, 233.3), (0.6, 166.7), (0.8, 100)):
            page.insert_text((88, y + 1.5), f"{value:.1f}", fontsize=4.3)
        for value in (0, 5, 10):
            x = 100 + value * 30
            page.insert_text((x - 1, 304), str(value), fontsize=4.3)
        shape = page.new_shape()
        shape.draw_polyline([(110, 280), (200, 220), (390, 120)])
        shape.finish(color=(0, 0, 1), closePath=False)
        shape.commit()

    paper = make_paper(tmp_path, draw)
    calibration = json.loads((extract_plot_data(paper, "fig_0001") / "calibration.json").read_text())
    [axes] = calibration["axes"]
    assert [point["value"] for point in axes["x"]["points"]] == [0, 5, 10]
    assert sorted(point["value"] for point in axes["y"]["points"]) == pytest.approx([0.2, 0.4, 0.6, 0.8])


def test_side_by_side_plots_get_their_own_x_labels(tmp_path):
    # From the vector fixture: two plots whose x labels share one row, with different ranges.
    def plot(page, x0, x1, top_value, curve_color, x_values):
        frame = page.new_shape()
        frame.draw_rect(pymupdf.Rect(x0, 100, x1, 300))
        frame.finish(color=(0, 0, 0))
        frame.commit()
        for value, y in ((0, 300), (50, 200), (100, 100)):
            page.insert_text((x0 - 20, y + 3), str(value), fontsize=8)
        low, high = x_values[0], x_values[-1]
        for value in x_values:
            x = x0 + (value - low) / (high - low) * (x1 - x0)
            text = str(value)
            page.insert_text((x - pymupdf.get_text_length(text, fontsize=8) / 2, 314), text, fontsize=8)
        shape = page.new_shape()
        shape.draw_polyline([(x0 + 10, 280), (x0 + 60, 220), (x1 - 10, 120)])
        shape.finish(color=curve_color, closePath=False)
        shape.commit()

    def draw(page):
        plot(page, 90, 240, 100, (0, 0, 1), [0, 5, 10])
        plot(page, 290, 440, 100, (1, 0, 0), [0, 100, 200])

    paper = make_paper(tmp_path, draw)
    # Widen the figure box to take in both plots.
    figures = json.loads((paper / "figures" / "figures.json").read_text())
    figures[0]["bbox"].update(x0=60, x1=450)
    (paper / "figures" / "figures.json").write_text(json.dumps(figures))

    out = extract_plot_data(paper, "fig_0001")
    calibration = json.loads((out / "calibration.json").read_text())
    assert len(calibration["axes"]) == 2
    assert [p["value"] for p in calibration["axes"][0]["x"]["points"]] == [0, 5, 10]
    assert [p["value"] for p in calibration["axes"][1]["x"]["points"]] == [0, 100, 200]
    assert calibration["axes"][0]["x"]["residual"] < 0.01
    assert calibration["axes"][0]["series"] == ["ax1_line_0000ff_solid.csv"]
    assert calibration["axes"][1]["series"] == ["ax2_line_ff0000_solid.csv"]
    x, _ = read_series(out / "ax2_line_ff0000_solid.csv")
    assert x.max() > 100  # in the second plot's own units


def test_power_labels_with_a_minus_drawn_as_a_path(tmp_path):
    # From the multi-panel fixture: matplotlib mathtext draws the minus of 10^-4 as a path.
    def draw(page):
        for exponent, y in ((4, 300), (3, 250), (2, 200), (1, 150), (0, 100)):
            page.insert_text((60, y + 3), "10", fontsize=8)
            base_right = 60 + pymupdf.get_text_length("10", fontsize=8)
            gap = 5 if exponent else 0.5
            if exponent:
                page.draw_line((base_right + 1, y - 2), (base_right + 4, y - 2), color=(0, 0, 0), width=1)
            page.insert_text((base_right + gap, y - 1), str(exponent), fontsize=5.5)
        for value, x in ((0, 100), (5, 250), (10, 400)):
            page.insert_text((x - 3, 316), str(value), fontsize=8)
        shape = page.new_shape()
        shape.draw_polyline([(110, 280), (200, 220), (390, 120)])
        shape.finish(color=(0, 0, 1), closePath=False)
        shape.commit()

    paper = make_paper(tmp_path, draw)
    calibration = json.loads((extract_plot_data(paper, "fig_0001") / "calibration.json").read_text())
    y_axis = calibration["axes"][0]["y"]
    assert y_axis["scale"] == "log"
    assert sorted(point["value"] for point in y_axis["points"]) == pytest.approx([1e-4, 1e-3, 1e-2, 1e-1, 1.0])
    assert not any("decrease" in warning for warning in calibration["warnings"])


def test_two_decade_labels_give_a_log_axis():
    # From the vector fixture: a log axis labelled only 10^-1 and 10^-2, which both scales fit exactly.
    for positions in ([112.0, 254.0], [112.000001, 254.0], [111.999999, 254.0]):
        assert fit_axis(positions, [0.1, 0.01]).scale == "log"
    assert fit_axis([100.0, 200.0], [1.0, 2.0]).scale == "linear"


def test_backwards_axes_are_flagged():
    upward = fit_axis([300.0, 200.0, 100.0], [0.0, 50.0, 100.0])  # y positions run downward
    assert axis_direction_warning(upward, "y") is None
    backwards = fit_axis([100.0, 200.0, 300.0], [0.0, 50.0, 100.0])
    assert "check the labels" in axis_direction_warning(backwards, "y")
    assert axis_direction_warning(backwards, "x") is None
    assert "check the labels" in axis_direction_warning(upward, "x")


def test_rasterized_figure_stops_with_a_clear_message(tmp_path):
    paper = make_paper(tmp_path, lambda page: None, kind="raster")
    with pytest.raises(PlotDataError, match="rasterized"):
        extract_plot_data(paper, "fig_0001")


def test_vector_figure_without_paths_stops(tmp_path):
    paper = make_paper(tmp_path, lambda page: None)
    with pytest.raises(PlotDataError, match="rasterized"):
        extract_plot_data(paper, "fig_0001")


def test_no_numeric_axes_stops(tmp_path):
    def draw(page):
        page.draw_rect(pymupdf.Rect(100, 100, 300, 300))

    paper = make_paper(tmp_path, draw)
    with pytest.raises(PlotDataError, match="axis labels"):
        extract_plot_data(paper, "fig_0001")


def test_unknown_figure_lists_the_known_ones(tmp_path):
    paper = make_paper(tmp_path, lambda page: None)
    with pytest.raises(PlotDataError, match="fig_0001"):
        extract_plot_data(paper, "fig_9999")


def test_parse_label():
    assert parse_label("3.5") == 3.5
    assert parse_label("−2") == -2  # the Unicode minus sign plots use
    assert parse_label("1e-3") == 0.001
    assert parse_label("time") is None


def test_fit_axis_needs_two_points():
    with pytest.raises(PlotDataError):
        fit_axis([10.0, 10.0], [1.0, 2.0])
