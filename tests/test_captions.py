import pytest

from paper_analyzer.engines.base import RawCaption
from paper_analyzer.extract.figures.captions import (
    TextBox,
    caption_from_engine,
    is_panel_label,
    link_by_order,
    looks_like_caption,
    nearest_caption,
    parse_caption_label,
    split_panel_fragments,
)
from paper_analyzer.models import BBox


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Fig. 3", ("figure", "3")),
        ("FIG. 3. Energy levels", ("figure", "3")),
        ("Figure S2: Supplementary data", ("figure", "S2")),
        ("Table 1", ("table", "1")),
        ("TABLE I: Transverse displacement", ("table", "I")),
        ("  Fig 12a. Detail", ("figure", "12a")),
        ("Figure A1. Appendix", ("figure", "A1")),
        ("Supplementary Figure 4: Extra", ("figure", "4")),
        ("Extended Data Fig. 1 | Setup", ("figure", "1")),
    ],
)
def test_parses_labels(text, expected):
    assert parse_caption_label(text) == expected


@pytest.mark.parametrize("text", ["Figures of merit", "The figure 3 shows", "Tablet 3", "Fig. A", ""])
def test_rejects_non_captions(text):
    assert parse_caption_label(text) is None


def test_body_sentence_is_not_a_caption():
    assert parse_caption_label("Figure 3 shows the fit") == ("figure", "3")
    assert not looks_like_caption("Figure 3 shows the fit")
    assert not looks_like_caption("Figure 3 (a) shows the fit")
    assert looks_like_caption("Figure 3: shows the fit")
    assert looks_like_caption("Figure 3 Schematic of the setup")
    assert looks_like_caption("FIG. 3. the setup")


@pytest.mark.parametrize("text", ["(a)", " (c) ", "(b):", "a", "(a) MNIST Multilayer Neural Network"])
def test_panel_labels(text):
    assert is_panel_label(text)


@pytest.mark.parametrize("text", ["FIG. 1: (a) foo", "Fig. 2", "(a) " + "x" * 200, "Schematic of the setup"])
def test_not_panel_labels(text):
    assert not is_panel_label(text)


def test_split_fragments():
    text = "FIG. 1: Mirror: (a) with a ray, (b) with the mount, (c) pictures."
    assert split_panel_fragments(text) == {"a": "with a ray", "b": "with the mount", "c": "pictures"}


def test_split_fragments_ignores_out_of_sequence_references():
    text = "(a) see panel (c) of ref (x). (b) other"
    assert split_panel_fragments(text) == {"a": "see panel (c) of ref (x)", "b": "other"}


def test_split_fragments_without_letters():
    assert split_panel_fragments("FIG. 1: nothing here") == {}


def test_engine_caption_keeps_layout_source():
    bbox = BBox(page=0, x0=0, y0=0, x1=1, y1=1)
    caption = caption_from_engine([RawCaption(text="FIG. 6: Noise density", bbox=bbox)], "figure")
    assert (caption.number, caption.label, caption.source) == ("6", "figure", "layout")
    assert caption.bbox == bbox


def test_engine_caption_without_a_label_has_no_number():
    caption = caption_from_engine([RawCaption(text="A schematic")], "figure")
    assert caption.number is None
    assert caption.label == "figure"


def box(y0, y1, text, x0=0.0, x1=100.0, page=0):
    return TextBox(text=text, bbox=BBox(page=page, x0=x0, y0=y0, x1=x1, y1=y1))


FIGURE = BBox(page=0, x0=0, y0=200, x1=100, y1=300)


def test_nearest_prefers_below_for_figures():
    above = box(170, 195, "Fig. 1: above")
    below = box(310, 330, "Fig. 2: below")
    assert nearest_caption(FIGURE, "figure", [above, below]) is below


def test_nearest_prefers_above_for_tables():
    above = box(170, 195, "Table 1: above")
    below = box(310, 330, "Table 2: below")
    assert nearest_caption(FIGURE, "table", [above, below]) is above


def test_nearest_falls_back_to_the_other_side():
    above = box(170, 195, "Fig. 1: above")
    assert nearest_caption(FIGURE, "figure", [above]) is above


def test_link_by_order_with_a_captions_page_before_the_figures():
    captions = [box(100, 120, f"Fig. {n}.", page=27) for n in (1, 2, 3)]
    # A seal on page 0 must not take part: only the figures after the list match its length.
    assert link_by_order([0, 28, 29, 30], captions) == {1: captions[0], 2: captions[1], 3: captions[2]}


def test_link_by_order_with_a_captions_page_after_the_figures():
    captions = [box(100, 120, f"Fig. {n}.", page=9) for n in (1, 2)]
    assert link_by_order([3, 5], captions) == {0: captions[0], 1: captions[1]}


def test_link_by_order_refuses_to_guess():
    captions = [box(100, 120, f"Fig. {n}.", page=5) for n in (1, 2)]
    assert link_by_order([6, 7, 8], captions) == {}  # counts differ
    assert link_by_order([4, 6], captions) == {}  # figures on both sides
    assert link_by_order([6], []) == {}


def test_nearest_ignores_wrong_label_page_column_and_body_text():
    assert nearest_caption(FIGURE, "figure", [box(310, 330, "Table 1: wrong label")]) is None
    assert nearest_caption(FIGURE, "figure", [box(310, 330, "Fig. 1: other page", page=1)]) is None
    assert nearest_caption(FIGURE, "figure", [box(310, 330, "Fig. 1: other column", x0=200, x1=300)]) is None
    assert nearest_caption(FIGURE, "figure", [box(310, 330, "Figure 1 shows the data")]) is None
    assert nearest_caption(FIGURE, "figure", [box(600, 620, "Fig. 1: too far")]) is None
