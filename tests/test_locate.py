import pymupdf

from paper_analyzer.engines.base import RawBlock, RawCaption
from paper_analyzer.extract.figures.locate import (
    _merge_rects,
    candidates_from_engine,
    classify_kind,
    expand_to_ink,
    fallback_candidates,
    graphic_rects,
    is_scanned_page,
)
from paper_analyzer.models import BBox
from paper_analyzer.pdf import Rect, open_pdf


def bbox(x0, y0, x1, y1, page=0):
    return BBox(page=page, x0=x0, y0=y0, x1=x1, y1=y1)


def figure(box, *captions):
    return RawBlock(type="figure", page=box.page, bbox=box, captions=list(captions), image_ref=f"i{box.x0}")


def caption(text, box):
    return RawCaption(text=text, bbox=box)


def test_panel_blocks_merge_into_the_captioned_figure():
    # Shape of FIG. 2 in the multi-panel fixture: two blocks, labels, caption under the second.
    left = figure(bbox(330, 60, 440, 230), caption("(c)", bbox(380, 230, 395, 240)))
    right = figure(
        bbox(445, 57, 550, 225),
        caption("(d)", bbox(485, 230, 498, 240)),
        caption("FIG. 2: (a) one. (b) two. (c) three. (d) four.", bbox(313, 250, 563, 340)),
    )
    [merged] = candidates_from_engine([left, right])
    assert len(merged.members) == 2
    assert {c.text for c in merged.panel_labels} == {"(c)", "(d)"}
    assert merged.captions[0].text.startswith("FIG. 2")
    assert set(merged.image_refs) == {"i330.0", "i445.0"}
    # The crop reaches the labels but not the caption
    assert merged.bbox.y1 == 240
    assert (merged.bbox.x0, merged.bbox.x1) == (330, 550)


def test_figures_with_their_own_captions_stay_separate():
    one = figure(bbox(50, 60, 280, 200), caption("FIG. 1: a", bbox(50, 205, 280, 225)))
    two = figure(bbox(50, 230, 280, 400), caption("FIG. 2: b", bbox(50, 405, 280, 425)))
    assert len(candidates_from_engine([one, two])) == 2


def test_orphan_in_the_next_column_does_not_merge():
    one = figure(bbox(50, 60, 280, 200), caption("FIG. 1: a", bbox(50, 205, 280, 225)))
    other_column = figure(bbox(300, 60, 560, 200))
    assert len(candidates_from_engine([one, other_column])) == 2


def test_orphan_below_a_caption_does_not_merge():
    one = figure(bbox(50, 60, 280, 200), caption("FIG. 1: a", bbox(50, 205, 280, 225)))
    below = figure(bbox(50, 230, 280, 400))
    assert len(candidates_from_engine([one, below])) == 2


def test_text_between_blocks_prevents_merge():
    one = figure(bbox(50, 60, 280, 200), caption("FIG. 1: a", bbox(50, 330, 280, 350)))
    two = figure(bbox(50, 230, 280, 320))
    text = RawBlock(type="text", page=0, bbox=bbox(50, 202, 280, 228), text="body")
    assert len(candidates_from_engine([one, text, two])) == 2


def test_unlabelled_uncaptioned_neighbours_stay_separate():
    assert len(candidates_from_engine([figure(bbox(50, 60, 280, 200)), figure(bbox(290, 60, 560, 200))])) == 2


def test_labelled_uncaptioned_neighbours_merge():
    one = figure(bbox(50, 60, 280, 200), caption("(a) MNIST", bbox(50, 202, 280, 215)))
    two = figure(bbox(290, 60, 560, 200), caption("(b) CIFAR", bbox(290, 202, 560, 215)))
    [merged] = candidates_from_engine([one, two])
    assert len(merged.panel_labels) == 2
    assert merged.bbox.y1 == 215


def test_only_figure_blocks_become_candidates():
    table = RawBlock(type="table", page=0, bbox=bbox(0, 0, 10, 10))
    assert candidates_from_engine([table]) == []


def _reopen(doc, number=0):
    """A page, opened through paper_analyzer.pdf once the test has drawn on it."""
    return open_pdf(doc.tobytes())[number]


def _page_with_plot():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    shape = page.new_shape()
    for i in range(10):
        shape.draw_line((100, 100 + i * 20), (300, 100 + i * 20))
    shape.draw_rect(pymupdf.Rect(100, 100, 300, 300))
    shape.finish(color=(0, 0, 0))
    shape.commit()
    page.insert_text((180, 318), "time (s)", fontsize=9)
    page.insert_text((80, 450), "A paragraph of body text, far below the plot.", fontsize=9)
    return doc, page


def test_fallback_finds_a_plot_and_pulls_in_its_axis_title():
    doc, page = _page_with_plot()
    [found] = fallback_candidates(_reopen(doc), 0, [], [], 2500)
    assert found.source == "fallback"
    assert found.bbox.y1 > 310  # includes the axis title just below
    assert found.bbox.y1 < 440  # but not the paragraph
    doc.close()


def test_fallback_ignores_what_the_engine_already_found():
    doc, page = _page_with_plot()
    known = candidates_from_engine([figure(bbox(95, 95, 305, 305))])
    assert fallback_candidates(_reopen(doc), 0, [], known, 2500) == []
    doc.close()


def test_fallback_ignores_a_stray_path_enclosing_a_known_figure():
    # From the vector fixture: a large path around a real figure that covers under half of it.
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.draw_rect(pymupdf.Rect(50, 30, 560, 500), color=(0.9, 0.9, 0.9))
    known = candidates_from_engine([figure(bbox(100, 150, 500, 300))])
    assert fallback_candidates(_reopen(doc), 0, [], known, 2500) == []
    doc.close()


def test_fallback_does_not_grow_over_captions_of_other_figures():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    shape = page.new_shape()
    for i in range(10):
        shape.draw_line((100, 100 + i * 20), (300, 100 + i * 20))
    shape.finish(color=(0, 0, 0))
    shape.commit()
    page.insert_text((180, 300), "FIG. 9: elsewhere", fontsize=9)
    other = RawBlock(
        type="figure",
        page=0,
        bbox=bbox(400, 400, 500, 500),
        captions=[RawCaption(text="FIG. 9: elsewhere", bbox=bbox(175, 289, 280, 304))],
    )
    known = candidates_from_engine([other])
    [found] = fallback_candidates(_reopen(doc), 0, [other], known, 2500)
    assert found.bbox.y1 < 285  # the plot's last line, and no further
    doc.close()


def test_fallback_ignores_boxed_text():
    doc, page = _page_with_plot()
    text = RawBlock(type="text", page=0, bbox=bbox(95, 95, 305, 305), text="theorem")
    assert fallback_candidates(_reopen(doc), 0, [text], [], 2500) == []
    doc.close()


def test_fallback_merges_nearby_drawing_groups_into_one_figure():
    # A plot and its legend drawn 6 pt apart: separate drawing clusters, but one figure.
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    plot = page.new_shape()
    for i in range(10):
        plot.draw_line((100, 100 + i * 20), (300, 100 + i * 20))
    plot.draw_rect(pymupdf.Rect(100, 100, 300, 300))
    plot.finish(color=(0, 0, 0))
    plot.commit()
    page.draw_rect(pymupdf.Rect(306, 100, 360, 140), color=(0, 0, 0))  # the legend
    page = _reopen(doc)
    assert len(graphic_rects(page)) == 2  # the merge, not the clustering, has to join them

    [found] = fallback_candidates(page, 0, [], [], 2500)
    assert (found.bbox.x0, found.bbox.y0) == (100, 100)
    assert (found.bbox.x1, found.bbox.y1) == (360, 300)
    doc.close()


def test_merge_rects_joins_chains_and_keeps_far_rects_apart():
    rects = [Rect(0, 0, 10, 10), Rect(15, 0, 30, 10), Rect(35, 0, 50, 10), Rect(200, 200, 210, 210)]
    assert _merge_rects(rects, 10) == [Rect(0, 0, 50, 10), Rect(200, 200, 210, 210)]


def test_rules_and_fraction_bars_are_not_graphics():
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_line((50, 50), (560, 50))
    page.draw_line((100, 200), (150, 200))
    assert graphic_rects(_reopen(doc)) == []
    doc.close()


def _png(width=200, height=100):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.set_rect(pix.irect, (120, 40, 40))
    return pix.tobytes("png")


def test_classify_kind():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(pymupdf.Rect(50, 50, 250, 150), stream=_png())
    page.draw_rect(pymupdf.Rect(50, 300, 250, 400))
    assert classify_kind(_reopen(doc), bbox(40, 40, 260, 160), False) == "raster"
    assert classify_kind(_reopen(doc), bbox(40, 290, 260, 410), False) == "vector"
    assert classify_kind(_reopen(doc), bbox(40, 40, 260, 410), False) == "mixed"
    assert classify_kind(_reopen(doc), bbox(400, 600, 500, 700), False) == "unknown"
    assert classify_kind(_reopen(doc), bbox(40, 40, 260, 160), True) == "scanned"
    doc.close()


def test_classify_kind_on_a_rotated_page():
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(pymupdf.Rect(100, 50, 200, 120))
    page.set_rotation(90)
    assert classify_kind(_reopen(doc), bbox(670, 90, 760, 210), False) == "vector"
    assert classify_kind(_reopen(doc), bbox(90, 40, 210, 130), False) == "unknown"
    doc.close()


def test_expand_to_ink_reaches_an_axis_title_but_not_specks_or_edges_or_text():
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.draw_rect(pymupdf.Rect(150, 100, 500, 400), color=(0, 0, 0), width=2)  # the plot frame
    page.draw_rect(pymupdf.Rect(110, 220, 130, 280), color=(0, 0, 0), fill=(0, 0, 0))  # axis title
    page.draw_rect(pymupdf.Rect(40, 300, 42, 302), color=(0, 0, 0), fill=(0, 0, 0))  # scanner speck
    page.draw_rect(pymupdf.Rect(0, 0, 612, 3), color=(0, 0, 0), fill=(0, 0, 0))  # scanner shadow
    page.draw_rect(pymupdf.Rect(150, 420, 500, 440), color=(0, 0, 0), fill=(0, 0, 0))  # a caption the engine read
    figure_box = bbox(148, 98, 502, 402)
    expanded = expand_to_ink(_reopen(doc), figure_box, [bbox(150, 418, 500, 442)])
    assert expanded.x0 <= 110
    assert expanded.x0 > 90  # the speck did not count
    assert expanded.y0 >= 94  # the shadow did not count (joining letters widens a mark by a few points)
    assert expanded.y1 <= 406  # the caption did not count
    doc.close()


def test_scanned_page_detection():
    doc = pymupdf.open()
    plain_text = doc.new_page()
    plain_text.insert_text((50, 50), "A normal page with enough text on it to count as a text layer.")
    assert not is_scanned_page(_reopen(doc, 0))

    image_only = doc.new_page()
    image_only.insert_image(pymupdf.Rect(100, 100, 300, 300), stream=_png())
    assert is_scanned_page(_reopen(doc, 1))

    ocr_scan = doc.new_page()
    ocr_scan.insert_image(ocr_scan.rect, stream=_png(), keep_proportion=False)
    ocr_scan.insert_text((50, 50), "Hidden OCR text layer on top of a scanned page image.", render_mode=3)
    assert is_scanned_page(_reopen(doc, 2))

    figure_page = doc.new_page()
    figure_page.insert_image(pymupdf.Rect(100, 100, 300, 300), stream=_png())
    figure_page.insert_text((50, 50), "A normal page with a figure and enough text for a text layer.")
    assert not is_scanned_page(_reopen(doc, 3))
    doc.close()
