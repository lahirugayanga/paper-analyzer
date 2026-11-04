import numpy as np
from PIL import Image, ImageDraw

from paper_analyzer.extract.figures.filters import is_too_small, perceptual_hash, repeated_indices
from paper_analyzer.models import BBox


def logo() -> Image.Image:
    image = Image.new("RGB", (120, 60), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((5, 5, 55, 55), fill="navy")
    draw.rectangle((70, 15, 115, 45), fill="darkred")
    return image


def noise(seed: int) -> Image.Image:
    data = np.random.default_rng(seed).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    return Image.fromarray(data, "RGB")


def test_area_threshold():
    assert is_too_small(BBox(page=0, x0=0, y0=0, x1=40, y1=40), 2500)
    assert not is_too_small(BBox(page=0, x0=0, y0=0, x1=60, y1=60), 2500)


def test_repeated_logo_is_found_and_real_figures_are_not():
    items = [
        (0, perceptual_hash(logo())),
        (1, perceptual_hash(logo().resize((240, 120)))),
        (2, perceptual_hash(logo())),
        (0, perceptual_hash(noise(1))),
        (1, perceptual_hash(noise(2))),
        (2, perceptual_hash(noise(3))),
    ]
    assert repeated_indices(items, 3) == {0, 1, 2}


def test_repeats_on_too_few_pages_are_kept():
    items = [(0, perceptual_hash(logo())), (1, perceptual_hash(logo())), (1, perceptual_hash(logo()))]
    assert repeated_indices(items, 3) == set()
