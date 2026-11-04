import pymupdf
import pytest
from PIL import Image

from paper_analyzer.extract.figures.crop import crop_png, padded_rect, render
from paper_analyzer.extract.figures.vector import export_vector
from paper_analyzer.models import BBox
from paper_analyzer.utils.coords import from_rect, unrotated_to_displayed

RED = (255, 0, 0)


def red_page(rotation=0):
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    page.draw_rect(pymupdf.Rect(100, 50, 200, 120), color=(1, 0, 0), fill=(1, 0, 0))
    page.set_rotation(rotation)
    return doc, page


def test_crop_is_rendered_at_the_requested_dpi_with_padding(tmp_path):
    doc, page = red_page()
    path = tmp_path / "sub" / "crop.png"
    crop_png(page, BBox(page=0, x0=100, y0=50, x1=200, y1=120), path, dpi=300, padding=4)
    with Image.open(path) as image:
        assert image.width == pytest.approx(108 * 300 / 72, abs=1)
        assert image.height == pytest.approx(78 * 300 / 72, abs=1)


def test_padding_is_clamped_to_the_page():
    doc, page = red_page()
    assert padded_rect(page, BBox(page=0, x0=0, y0=0, x1=10, y1=10), 4) == pymupdf.Rect(0, 0, 14, 14)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_raster_and_vector_crops_find_the_figure_on_rotated_pages(tmp_path, rotation):
    doc, page = red_page(rotation)
    displayed = unrotated_to_displayed(pymupdf.Rect(100, 50, 200, 120), page)
    bbox = from_rect(displayed, 0)

    image = render(page, bbox, dpi=72)
    assert image.size == (round(displayed.width), round(displayed.height))
    assert image.getpixel((image.width // 2, image.height // 2)) == RED

    path = tmp_path / "fig.pdf"
    export_vector(doc, page, bbox, path, padding=0)
    with pymupdf.open(path) as out:
        assert out[0].rect.width == pytest.approx(displayed.width, abs=0.5)
        assert out[0].rect.height == pytest.approx(displayed.height, abs=0.5)
        pix = out[0].get_pixmap(dpi=72, alpha=False)
        assert pix.pixel(pix.width // 2, pix.height // 2) == RED
        # The whole crop is the figure, so a corner is red too: the clip landed in the right place.
        assert pix.pixel(2, 2) == RED


def test_vector_export_can_also_write_svg(tmp_path):
    doc, page = red_page()
    path = tmp_path / "fig.pdf"
    export_vector(doc, page, BBox(page=0, x0=100, y0=50, x1=200, y1=120), path, padding=4, svg=True)
    assert path.with_suffix(".svg").read_text().lstrip().startswith("<")
