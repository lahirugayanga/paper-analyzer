import random

import pymupdf
import pytest

from paper_analyzer.pdf import Rect, open_pdf


def _random_rect(rng):
    """Mostly small integers, so edges touch and rects come out empty or inverted; sometimes decimals."""
    if rng.random() < 0.5:
        return tuple(float(rng.randint(0, 8)) for _ in range(4))
    return tuple(rng.uniform(0, 600) for _ in range(4))


@pytest.mark.parametrize("seed", range(5))
def test_rect_matches_pymupdf(seed):
    # Step 2 replaces PyMuPDF; until then, Rect must give exactly what PyMuPDF gave, float32 rounding included.
    rng = random.Random(seed)
    for _ in range(2000):
        a, b = _random_rect(rng), _random_rect(rng)
        ours, theirs = Rect(a), pymupdf.Rect(a)
        point = (rng.choice([b[0], rng.uniform(0, 600)]), rng.choice([b[1], rng.uniform(0, 600)]))
        assert tuple(ours & b) == tuple(theirs & b)
        assert tuple(ours | b) == tuple(theirs | b)
        assert tuple(ours + b) == tuple(theirs + b)
        assert abs(ours) == abs(theirs)
        assert (ours.width, ours.height, ours.is_empty) == (theirs.width, theirs.height, theirs.is_empty)
        assert ours.intersects(b) == theirs.intersects(b)
        assert ours.contains(b) == theirs.contains(b)
        assert ours.contains(point) == bool(theirs.contains(point))
        assert (ours == b) == (theirs == b)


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
