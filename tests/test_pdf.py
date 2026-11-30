import random

import pymupdf
import pytest

from paper_analyzer.pdf import Rect, open_pdf


def _random_rect(rng, integers):
    if integers:
        return tuple(float(rng.randint(0, 8)) for _ in range(4))
    return tuple(rng.uniform(0, 600) for _ in range(4))


@pytest.mark.parametrize("seed", range(5))
def test_rect_follows_pymupdf(seed):
    # The code using Rect was written against pymupdf.Rect. Small integers make edges touch and rects come out empty
    # or inverted, where its rules matter; decimals check the arithmetic, to within MuPDF's float32 rounding.
    rng = random.Random(seed)
    for _ in range(2000):
        integers = rng.random() < 0.5
        a, b = _random_rect(rng, integers), _random_rect(rng, integers)
        ours, theirs = Rect(a), pymupdf.Rect(a)

        def same(x, y):
            return tuple(x) == (tuple(y) if integers else pytest.approx(tuple(y), rel=1e-6))

        point = (rng.choice([b[0], rng.uniform(0, 600)]), rng.choice([b[1], rng.uniform(0, 600)]))
        assert same(ours & b, theirs & b)
        assert same(ours | b, theirs | b)
        assert same(ours + b, theirs + b)
        assert abs(ours) == pytest.approx(abs(theirs))
        assert (ours.width, ours.height, ours.is_empty) == (theirs.width, theirs.height, theirs.is_empty)
        assert ours.intersects(b) == theirs.intersects(b)
        assert ours.contains(b) == theirs.contains(b)
        assert ours.contains(point) == bool(theirs.contains(point))
        assert (ours == b) == (theirs == b)


def _png():
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 10), False)
    pix.set_rect(pix.irect, (0, 0, 255))
    return pix.tobytes("png")


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("mediabox", [None, (-30, -40, 600, 800)])
@pytest.mark.parametrize("cropbox", [None, (60, 90, 560, 760)])
def test_coordinates_match_pymupdf_on_turned_and_cropped_pages(rotation, mediabox, cropbox):
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(pymupdf.Rect(100, 150, 200, 220), color=(1, 0, 0), fill=(1, 0, 0))
    page.insert_image(pymupdf.Rect(400, 500, 500, 550), stream=_png())
    page.insert_text((120, 400), "Figure 1: hello", fontsize=10)
    if mediabox:
        page.set_mediabox(pymupdf.Rect(*mediabox))
    if cropbox:
        page.set_cropbox(pymupdf.Rect(*cropbox))
    page.set_rotation(rotation)
    reference = pymupdf.open(stream=doc.tobytes())[0]
    displayed = reference.rotation_matrix

    with open_pdf(doc.tobytes()) as ours:
        mine = ours[0]
        assert tuple(mine.rect) == pytest.approx(tuple(reference.rect))
        [drawing] = mine.drawing_rects()
        assert tuple(drawing) == pytest.approx(tuple(reference.get_drawings()[0]["rect"] * displayed), abs=0.01)
        [image] = mine.image_rects()
        assert tuple(image) == pytest.approx(tuple(pymupdf.Rect(reference.get_image_info()[0]["bbox"]) * displayed), abs=0.01)
        assert [word.text for word in mine.words()] == ["Figure", "1:", "hello"]
        # Glyph boxes differ between libraries by a few points: MuPDF uses the font's ascent and descent.
        expected = pymupdf.Rect(reference.get_text("words")[0][:4]) * displayed
        assert tuple(mine.words()[0].rect) == pytest.approx(tuple(expected), abs=4.5)
        image = mine.render(72, clip=drawing)
        assert image.getpixel((image.width // 2, image.height // 2)) == (255, 0, 0)


def test_rect_center_and_equality():
    rect = Rect(0, 0, 3, 5)
    assert rect.center == (1.5, 2.5)
    assert rect.center.x == 1.5
    assert rect == (0, 0, 3, 5)
    assert rect == Rect(rect)
    assert rect != (0, 0, 3)
    assert Rect() == (0, 0, 0, 0)


def _red_rect_pdf(rotation):
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(pymupdf.Rect(100, 50, 200, 120), color=(1, 0, 0), fill=(1, 0, 0))
    page.insert_text((100, 300), "label", fontsize=12)
    page.set_rotation(rotation)
    return doc.tobytes()


def test_rotated_page_gives_displayed_coordinates():
    with open_pdf(_red_rect_pdf(90)) as doc:
        page = doc[0]
        assert (page.rect.width, page.rect.height) == (800, 600)
        [drawn] = page.drawing_rects()
        assert drawn.width == pytest.approx(70)  # rotated: width and height swap
        assert drawn.height == pytest.approx(100)
        assert page.rect.contains(drawn)
        [cluster] = page.drawing_clusters()
        assert tuple(cluster) == pytest.approx(tuple(drawn))
        # A clip in displayed coordinates lands on the drawing.
        image = page.render(72, clip=drawn)
        assert image.getpixel((image.width // 2, image.height // 2)) == (255, 0, 0)
        # Text is displayed too: the word is taller than wide on a quarter turn.
        [word] = page.words()
        assert word.text == "label"
        assert word.rect.height > word.rect.width


def test_unrotated_page_keeps_pdf_coordinates():
    with open_pdf(_red_rect_pdf(0)) as doc:
        page = doc[0]
        assert page.drawing_rects() == [Rect(100, 50, 200, 120)]
        assert page.rect == Rect(0, 0, 600, 800)


def test_open_from_path_or_bytes(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(_red_rect_pdf(0))
    with open_pdf(path) as from_path, open_pdf(path.read_bytes()) as from_bytes:
        assert len(from_path) == len(from_bytes) == 1
        assert [page.text() for page in from_path] == [page.text() for page in from_bytes]


def test_gray_render_and_drawings():
    with open_pdf(_red_rect_pdf(0)) as doc:
        page = doc[0]
        gray = page.render(72, gray=True)
        assert gray.mode == "L"
        assert gray.size == (600, 800)
        [drawing] = page.drawings()
        assert drawing.filled
        assert drawing.fill == pytest.approx((1, 0, 0))
        assert drawing.dashes in ("", "[] 0")
        assert drawing.items[0][0] == "re"
