from paper_analyzer.utils.naming import MAX_NAME_CHARS, item_id, sanitize_name, with_hash_suffix


def test_strips_unsafe_and_collapses_whitespace():
    assert sanitize_name('  a:b/c\\d*e?f"g<h>i|j  ') == "a b c d e f g h i j"
    assert sanitize_name("two   spaces\tand\nnewlines") == "two spaces and newlines"


def test_strips_trailing_dots_and_empty_names():
    assert sanitize_name("paper v2...") == "paper v2"
    assert sanitize_name("???") == "document"
    assert sanitize_name("") == "document"


def test_windows_reserved_names_are_prefixed():
    assert sanitize_name("CON") == "_CON"


def test_length_is_capped_in_chars_and_bytes():
    assert len(sanitize_name("a" * 300)) == MAX_NAME_CHARS
    assert len(sanitize_name("量" * 300).encode("utf-8")) <= 200


def test_collision_suffix_is_stable_and_capped():
    first = with_hash_suffix("paper", "paper .pdf")
    assert first == with_hash_suffix("paper", "paper .pdf")
    assert first != with_hash_suffix("paper", "paper  .pdf")
    assert first.startswith("paper_")
    assert len(with_hash_suffix("a" * 100, "key")) == MAX_NAME_CHARS


def test_item_id():
    assert item_id("fig", 1) == "fig_0001"
