"""Safe folder names and output ids."""

from __future__ import annotations

import re

from paper_analyzer.utils.hashing import short_hash

MAX_NAME_CHARS = 100
MAX_NAME_BYTES = 200  # most filesystems cap a name at 255 bytes, and non-ASCII names hit that first

_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_WHITESPACE = re.compile(r"\s+")
_WINDOWS_RESERVED = {"con", "prn", "aux", "nul"} | {f"{d}{i}" for d in ("com", "lpt") for i in range(1, 10)}


def _cap(name: str, max_chars: int, max_bytes: int) -> str:
    name = name[:max_chars]
    while len(name.encode("utf-8")) > max_bytes:
        name = name[:-1]
    return name


def sanitize_name(name: str, max_chars: int = MAX_NAME_CHARS) -> str:
    """Strip unsafe characters, collapse whitespace and cap the length of a folder name."""
    cleaned = _WHITESPACE.sub(" ", _UNSAFE.sub(" ", name)).strip(" .")
    cleaned = _cap(cleaned, max_chars, MAX_NAME_BYTES).rstrip(" .")
    if not cleaned:
        return "document"
    if cleaned.lower() in _WINDOWS_RESERVED:
        return f"_{cleaned}"
    return cleaned


def with_hash_suffix(name: str, key: str) -> str:
    """Append a short hash of key, used when two PDFs sanitize to the same folder name."""
    suffix = f"_{short_hash(key)}"
    return _cap(name, MAX_NAME_CHARS - len(suffix), MAX_NAME_BYTES - len(suffix)).rstrip(" .") + suffix


def item_id(prefix: str, index: int) -> str:
    """item_id("fig", 1) -> "fig_0001"."""
    return f"{prefix}_{index:04d}"


def page_image_path(page: int) -> str:
    """page_image_path(4) -> "page_images/page_004.png". Pages are 0-indexed, like bboxes."""
    return f"page_images/page_{page:03d}.png"
