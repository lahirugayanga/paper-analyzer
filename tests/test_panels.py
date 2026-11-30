import pymupdf
from PIL import Image, ImageDraw

from paper_analyzer.extract.figures.locate import FigureCandidate
from paper_analyzer.extract.figures.panels import components_by_gap, reading_order, split_panels
from paper_analyzer.models import BBox
from paper_analyzer.pdf import open_pdf


def bbox(x0, y0, x1, y1):
    return BBox(page=0, x0=x0, y0=y0, x1=x1, y1=y1)


def test_components_split_on_whitespace_and_absorb_labels():
    image = Image.new("RGB", (400, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 30, 180, 190), fill="black")
    draw.rectangle((220, 30, 390, 190), fill="black")
    draw.rectangle((90, 5, 100, 15), fill="black")  # a small label above the left panel
    assert len(components_by_gap(image, 25)) == 2


def test_reading_order_rows_then_columns():
    bottom_left, top_right = bbox(0, 100, 50, 150), bbox(60, 0, 110, 50)
    top_left, bottom_right = bbox(0, 0, 50, 50), bbox(60, 100, 110, 150)
    ordered = reading_order([bottom_right, top_right, bottom_left, top_left])
    assert ordered == [top_left, top_right, bottom_left, bottom_right]


def _reopen(doc):
    """The first page, opened through paper_analyzer.pdf once the test has drawn on it."""
    return open_pdf(doc.tobytes())[0]


def _two_panel_page():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    for x0, x1 in ((100, 250), (300, 450)):
        shape = page.new_shape()
        for i in range(6):
            shape.draw_line((x0, 100 + i * 20), (x1, 100 + i * 20))
        shape.finish(color=(0, 0, 0))
        shape.commit()
    return doc, page


def test_split_vector_panels_when_count_matches():
    doc, page = _two_panel_page()
    candidate = FigureCandidate(bbox=bbox(90, 90, 460, 210))
    split = split_panels(_reopen(doc), candidate, "vector", ["a", "b"])
    assert split is not None
    assert split.assumed_order  # no labels on the page: letters come from reading order
    assert split.boxes["a"].x1 < split.boxes["b"].x0
    doc.close()


def test_labels_on_the_page_decide_the_letters():
    doc, page = _two_panel_page()
    page.insert_text((360, 95), "(a)", fontsize=9)
    page.insert_text((160, 95), "(b)", fontsize=9)
    candidate = FigureCandidate(bbox=bbox(90, 80, 460, 210))
    split = split_panels(_reopen(doc), candidate, "vector", ["a", "b"])
    assert split is not None
    assert not split.assumed_order
    assert split.boxes["a"].x0 > split.boxes["b"].x0  # (a) is the right-hand panel here
    doc.close()


def test_no_split_when_count_does_not_match():
    doc, page = _two_panel_page()
    candidate = FigureCandidate(bbox=bbox(90, 90, 460, 210))
    assert split_panels(_reopen(doc), candidate, "vector", ["a", "b", "c", "d", "e"]) is None
    assert split_panels(_reopen(doc), candidate, "vector", ["a"]) is None
    doc.close()


def test_engine_members_are_used_when_count_matches():
    doc, page = _two_panel_page()
    left, right = bbox(95, 95, 255, 205), bbox(295, 95, 455, 205)
    candidate = FigureCandidate(bbox=bbox(90, 90, 460, 210), members=[left, right])
    split = split_panels(_reopen(doc), candidate, "mixed", ["a", "b"])
    assert split is not None
    assert split.boxes["a"] == left
    assert split.boxes["b"] == right
    doc.close()
