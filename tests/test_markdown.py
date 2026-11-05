from paper_analyzer.engines.base import RawBlock, RawCaption
from paper_analyzer.extract.markdown import MarkdownInputs, add_page_markers, fraction_inside, normalize, rewrite_markdown
from paper_analyzer.models import BBox, Caption, Figure


def figure(number, id):
    caption = Caption(text=f"FIG. {number}: About {number}.", label="figure", number=str(number), bbox=None, source="layout")
    box = BBox(page=0, x0=0, y0=0, x1=1, y1=1)
    return Figure(id=id, bbox=box, kind="vector", image_path=f"figures/{id}.png", vector_path=None, caption=caption)


ENGINE = """# Title

Some body text.

![](images/a.jpg)

(c)

![](images/b.jpg)

(d)

FIG. 1: About 1.

More body.

![](images/logo.jpg)

![](images/unknown.jpg)

$$
E = mc^2
$$
"""


def test_panel_blocks_become_one_image_with_its_caption():
    fig = figure(1, "fig_0001")
    out, unplaced = rewrite_markdown(
        ENGINE,
        MarkdownInputs(
            figures=[fig],
            figure_refs={"images/a.jpg": "fig_0001", "images/b.jpg": "fig_0001"},
            dropped_refs=["images/logo.jpg"],
            remove_texts=["(c)", "(d)", "FIG. 1: About 1."],
        ),
    )
    assert unplaced == []
    assert out.count("figures/fig_0001.png") == 1
    assert out.count("FIG. 1: About 1.") == 1
    assert "(c)" not in out
    assert "images/a.jpg" not in out
    # The caption directly follows the image
    assert "![Figure 1](figures/fig_0001.png)\n\nFIG. 1: About 1." in out
    assert "logo" not in out
    assert "engine_raw/images/unknown.jpg" in out  # never a dangling link
    assert "$$\nE = mc^2\n$$" in out


def test_figure_without_engine_link_goes_where_its_caption_was():
    fig = figure(2, "fig_0002")
    fig.caption.source = "regex"
    out, unplaced = rewrite_markdown("Text.\n\nFIG. 2: About 2.\n\nMore.\n", MarkdownInputs(figures=[fig], figure_refs={}))
    assert unplaced == []
    assert out == "Text.\n\n![Figure 2](figures/fig_0002.png)\n\nFIG. 2: About 2.\n\nMore.\n"


def test_figure_with_no_place_is_appended_and_reported():
    fig = figure(3, "fig_0003")
    out, unplaced = rewrite_markdown("Text.\n", MarkdownInputs(figures=[fig], figure_refs={}))
    assert unplaced == ["fig_0003"]
    assert "Figures not placed" in out
    assert "figures/fig_0003.png" in out


def test_text_inside_a_figure_is_removed():
    out, _ = rewrite_markdown(
        "Body one.\n\n1.0 0.5 0.0\n\nBody two.\n",
        MarkdownInputs(figures=[], figure_refs={}, remove_texts=["1.0 0.5 0.0"]),
    )
    assert out == "Body one.\n\nBody two.\n"


def test_short_label_only_removed_right_after_a_figure():
    fig = figure(1, "fig_0001")
    out, _ = rewrite_markdown(
        "(a)\n\n![](images/a.jpg)\n\n(a)\n\nBody (a) stays.\n",
        MarkdownInputs(figures=[fig], figure_refs={"images/a.jpg": "fig_0001"}, remove_texts=["(a)"]),
    )
    assert out.count("(a)") == 2  # the first paragraph, which precedes the image, and the body text


def test_normalize_ignores_markup():
    assert normalize("FIG. <sup>1</sup>: *About*") == normalize("FIG. 1: About")


def test_fraction_inside():
    outer = BBox(page=0, x0=0, y0=0, x1=10, y1=10)
    assert fraction_inside(BBox(page=0, x0=2, y0=2, x1=4, y1=4), outer) == 1.0
    assert fraction_inside(BBox(page=0, x0=5, y0=0, x1=15, y1=10), outer) == 0.5
    assert fraction_inside(BBox(page=1, x0=2, y0=2, x1=4, y1=4), outer) == 0.0


def block(page, text=None, **fields):
    return RawBlock(type="text", page=page, bbox=BBox(page=page, x0=0, y0=0, x1=1, y1=1), text=text, **fields)


MARKER_0 = "<!-- page image: page_images/page_000.png -->"
MARKER_1 = "<!-- page image: page_images/page_001.png -->"
MARKER_2 = "<!-- page image: page_images/page_002.png -->"


def test_page_markers_appear_where_the_page_changes():
    markdown = "First on page zero.\n\nStill on page zero.\n\nNow on page one.\n"
    blocks = [block(0, "First on page zero."), block(0, "Still on page zero."), block(1, "Now on page one.")]
    assert add_page_markers(markdown, blocks, []) == (
        f"{MARKER_0}\n\nFirst on page zero.\n\nStill on page zero.\n\n{MARKER_1}\n\nNow on page one.\n"
    )


def test_page_markers_match_equations_styling_and_links():
    markdown = "**Bold** $x$ text.\n\n$$\nE = mc^2\n$$\n\nSee [the paper](https://example.org/a).\n\n| a |\n"
    blocks = [
        block(0, "Bold $x$ text."),
        block(1, latex="E = mc^2"),
        block(2, "See the paper."),
        block(3, markdown="| a |"),
    ]
    out = add_page_markers(markdown, blocks, [])
    assert out.index(MARKER_1) < out.index("E = mc^2") < out.index(MARKER_2) < out.index("See [the paper]")


def test_page_markers_use_the_figure_box_and_captions():
    fig = figure(1, "fig_0001")
    fig.bbox = BBox(page=1, x0=0, y0=0, x1=1, y1=1)
    markdown = "Body one.\n\n![Figure 1](figures/fig_0001.png)\n\nFIG. 1: About 1.\n\nBody two.\n"
    blocks = [block(0, "Body one."), block(1, captions=[RawCaption(text="FIG. 1: About 1.")]), block(1, "Body two.")]
    out = add_page_markers(markdown, blocks, [fig])
    assert out == f"{MARKER_0}\n\nBody one.\n\n{MARKER_1}\n\n![Figure 1](figures/fig_0001.png)\n\nFIG. 1: About 1.\n\nBody two.\n"


def test_unmatched_paragraph_stays_on_the_current_page():
    markdown = "On page one.\n\nThis paragraph matches no block.\n\nOn page two.\n"
    blocks = [block(1, "On page one."), block(2, "On page two.")]
    out = add_page_markers(markdown, blocks, [])
    assert out.index(MARKER_1) < out.index("On page one") < out.index("matches no block") < out.index(MARKER_2)


def test_repeated_short_paragraph_does_not_derail_the_alignment():
    markdown = "where\n\nAlpha paragraph.\n\nBeta paragraph.\n\nwhere\n\nGamma paragraph.\n"
    blocks = [block(0, "Alpha paragraph."), block(0, "Beta paragraph."), block(1, "where"), block(1, "Gamma paragraph.")]
    out = add_page_markers(markdown, blocks, [])
    assert out.count("page image") == 2
    assert out.index("Beta paragraph") < out.index(MARKER_1) < out.index("Gamma paragraph")
