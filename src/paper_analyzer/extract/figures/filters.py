"""Filters for junk images: too small, or repeated across pages (logos, journal banners)."""

from __future__ import annotations

from collections.abc import Sequence

import imagehash
from PIL import Image

from paper_analyzer.models import BBox

HASH_DPI = 72  # render resolution for hashing
_MAX_HASH_DISTANCE = 2


def bbox_area(bbox: BBox) -> float:
    return max(0.0, bbox.x1 - bbox.x0) * max(0.0, bbox.y1 - bbox.y0)


def is_too_small(bbox: BBox, min_area: float) -> bool:
    return bbox_area(bbox) < min_area


def perceptual_hash(image: Image.Image) -> imagehash.ImageHash:
    return imagehash.phash(image)


def repeated_indices(hashes: Sequence[tuple[int, imagehash.ImageHash]], min_pages: int) -> set[int]:
    """Indices of items whose hash also occurs, near enough, on at least min_pages distinct pages.

    hashes holds one (page, hash) per item.
    """
    repeated: set[int] = set()
    for index, (_, current) in enumerate(hashes):
        matches = [i for i, (_, other) in enumerate(hashes) if current - other <= _MAX_HASH_DISTANCE]
        if len({hashes[i][0] for i in matches}) >= min_pages:
            repeated.update(matches)
    return repeated
