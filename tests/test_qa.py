from paper_analyzer.models import BBox, Caption, Equation, Figure, Table
from paper_analyzer.qa.checks import (
    bbox_issues,
    caption_issues,
    equation_issues,
    equation_symbol_issues,
    garbled_text_issues,
    is_garbled,
    missed_figure_issues,
    numbering_issues,
    parse_number,
    references_in_text,
    text_words,
    unreferenced_issues,
)

BOX = BBox(page=0, x0=0, y0=0, x1=10, y1=10)


def cap(number, label="figure", source="layout"):
    return Caption(text=f"Fig. {number}", label=label, number=number, bbox=BOX, source=source)


def fig(number=None, id="fig_0001", page=0, caption=None):
    return Figure(
        id=id,
        bbox=BBox(page=page, x0=0, y0=0, x1=10, y1=10),
        kind="vector",
        image_path="x.png",
        vector_path=None,
        caption=caption if caption else (cap(number) if number else None),
    )


def table(number=None):
    caption = cap(number, label="table") if number else None
    return Table(id="table_0001", bbox=BOX, image_path="t.png", html=None, markdown=None, caption=caption)


def codes(issues):
    return [issue.code for issue in issues]


def test_parse_number():
    assert parse_number("3") == ("", 3, "")
    assert parse_number("S12b") == ("S", 12, "b")
    assert parse_number("IV") == ("", 4, "")
    assert parse_number("XIV") == ("", 14, "")
    assert parse_number("3.1") is None


def test_clean_numbering_has_no_issues():
    assert numbering_issues([cap("1"), cap("2"), cap("3")], "FIG", "Figure") == []


def test_gap_is_detected():
    issues = numbering_issues([cap("1"), cap("3")], "FIG", "Figure")
    assert codes(issues) == ["FIG_NUMBER_GAP"]
    assert "2" in issues[0].message


def test_missing_first_number_is_a_gap():
    assert codes(numbering_issues([cap("2"), cap("3")], "FIG", "Figure")) == ["FIG_NUMBER_GAP"]


def test_duplicate_is_detected():
    assert codes(numbering_issues([cap("1"), cap("2"), cap("2")], "FIG", "Figure")) == ["FIG_NUMBER_DUPLICATE"]


def test_out_of_order_is_detected():
    assert codes(numbering_issues([cap("2"), cap("1")], "FIG", "Figure")) == ["FIG_NUMBER_ORDER"]


def test_sub_figures_are_not_duplicates():
    assert numbering_issues([cap("1a"), cap("1b"), cap("2")], "FIG", "Figure") == []


def test_supplementary_series_are_separate():
    assert numbering_issues([cap("1"), cap("2"), cap("S1"), cap("S2")], "FIG", "Figure") == []


def test_roman_table_numbers():
    numbers = [cap(n, label="table") for n in ("I", "II", "IV")]
    issues = numbering_issues(numbers, "TABLE", "Table")
    assert codes(issues) == ["TABLE_NUMBER_GAP"]
    assert "3" in issues[0].message


def test_references_in_text():
    figures, tables = references_in_text(
        "As in Fig. 3 and Figure 5. See Figs. 7-9 and Figures 11, 12. In Table I and Table 2. Figure S4."
    )
    assert figures == {"3", "5", "7", "8", "9", "11", "12", "S4"}
    assert tables == {"I", "2"}


def test_unreferenced_figure_is_info():
    issues = unreferenced_issues([fig("1"), fig("2", id="fig_0002")], [], "Only Fig. 1 is mentioned.")
    assert codes(issues) == ["CAPTION_NOT_REFERENCED"]
    assert issues[0].ref == "fig_0002"
    assert issues[0].severity == "info"


def test_sub_figure_counts_as_referenced_by_its_base_number():
    assert unreferenced_issues([fig("3a")], [], "See Fig. 3.") == []


def test_caption_issues():
    regex = fig(caption=cap("1", source="regex"))
    assert codes(caption_issues([regex], [], [])) == ["CAPTION_FROM_REGEX"]
    assert codes(caption_issues([fig()], [], [])) == ["CAPTION_MISSING"]
    assert codes(caption_issues([], [table()], [])) == ["CAPTION_MISSING"]
    assert codes(caption_issues([], [], [cap("9")])) == ["CAPTION_WITHOUT_ITEM"]
    assert codes(caption_issues([fig(caption=cap("1", label="table"))], [], [])) == ["CAPTION_LABEL_MISMATCH"]


def test_equation_issues_only_flags_failures():
    good = Equation(id="eq_0001", bbox=None, latex="x", display=True, image_path=None, compiles=True)
    unknown = Equation(id="eq_0002", bbox=None, latex="y", display=True, image_path=None, compiles=None)
    bad = Equation(id="eq_0003", bbox=None, latex="\\frac{", display=True, image_path=None, compiles=False)
    assert [issue.ref for issue in equation_issues([good, unknown, bad])] == ["eq_0003"]


def test_missed_figures():
    issues = missed_figure_issues([0, 1], [fig("1", page=0)])
    assert codes(issues) == ["POSSIBLE_MISSED_FIGURE"]
    assert "Page 2" in issues[0].message


def test_bbox_sanity():
    outside = BBox(page=0, x0=0, y0=0, x1=700, y1=10)
    wrong_page = BBox(page=5, x0=0, y0=0, x1=7, y1=10)
    issues = bbox_issues([("ok", BOX), ("out", outside), ("gone", wrong_page)], [(612, 792)])
    assert codes(issues) == ["BBOX_OUT_OF_PAGE", "BBOX_BAD_PAGE"]
    assert all(issue.severity == "error" for issue in issues)


def inline(latex, page=0, id="eq_0001"):
    return Equation(id=id, bbox=None, latex=latex, display=False, page=page, image_path=None, compiles=None)


def test_unknown_named_math_is_flagged():
    equation = inline(r"N_{\mathrm{TXG},i}^{\mathrm{TM}} + N_{\mathrm{drug}}^{\mathrm{TX}}")
    issues = equation_symbol_issues([equation], {0: {"drug", "TX", "RX"}})
    assert codes(issues) == ["EQUATION_UNKNOWN_SYMBOL"]
    assert issues[0].ref == "eq_0001"
    assert issues[0].message.startswith("TM, TXG not found")


def test_known_and_single_letter_named_math_passes():
    equation = inline(r"\mathrm{d} x + \text {if} + \operatorname{erfc}(x)")
    assert equation_symbol_issues([equation], {0: {"if", "erfc"}}) == []


def test_latex_commands_inside_named_math_are_not_words():
    assert equation_symbol_issues([inline(r"0.36\mathrm{\AA}")], {0: {"nm"}}) == []


def test_subscript_glued_to_its_one_letter_symbol_counts_as_found():
    assert equation_symbol_issues([inline(r"U_{\mathrm{invert}}")], {0: {"Uinvert"}}) == []


def test_a_short_misread_inside_a_longer_word_is_still_flagged():
    issues = equation_symbol_issues([inline(r"\mathrm{og}(T)")], {0: {"log", "polylog"}})  # the page says log(T)
    assert codes(issues) == ["EQUATION_UNKNOWN_SYMBOL"]


def test_pages_without_a_usable_text_layer_are_skipped():
    equation = inline(r"\mathrm{TXG}", page=1)
    assert equation_symbol_issues([equation], {0: {"TX"}}) == []  # scanned, so left out of page_words
    assert equation_symbol_issues([equation], {1: set()}) == []
    assert equation_symbol_issues([inline(r"\mathrm{TXG}", page=None)], {0: {"TX"}}) == []


def test_text_words_handles_ligatures_and_line_break_hyphens():
    words = text_words("e\ufb03cient localiza-\ntion")
    assert "efficient" in words
    assert "localization" in words


def test_garbled_text_is_detected():
    assert is_garbled("Left \ud466-axis: \ud43e1 versus \ud702")  # math letters cut to Hangul
    assert is_garbled("infected \x03ssue")
    assert is_garbled("broken \ufffd character")
    assert not is_garbled("Plain text with $\\eta$ and \U0001d702")
    assert not is_garbled("\ud55c\uad6d\uc5b4 \ub17c\ubb38")  # real Korean, which also has lower syllables


def test_garbled_text_reports_each_text_once_with_its_page():
    issues = garbled_text_issues([("bad \x03", 2, "fig_0001"), ("bad \x03", 2, None), ("fine", 3, None)])
    assert codes(issues) == ["TEXT_GARBLED"]
    assert issues[0].ref == "fig_0001"
    assert issues[0].page_image == "page_images/page_002.png"


def test_issues_name_the_page_image_counting_from_zero():
    missed = missed_figure_issues([4], [])[0]
    assert "Page 5" in missed.message
    assert missed.page_image == "page_images/page_004.png"

    duplicate = BBox(page=3, x0=0, y0=0, x1=10, y1=10)
    second = Caption(text="Fig. 1", label="figure", number="1", bbox=duplicate, source="layout")
    issue = numbering_issues([cap("1"), second], "FIG", "Figure")[0]
    assert issue.code == "FIG_NUMBER_DUPLICATE"
    assert issue.page_image == "page_images/page_003.png"

    assert numbering_issues([cap("1"), cap("3")], "FIG", "Figure")[0].page_image is None  # a gap has no single page
    outside = BBox(page=1, x0=0, y0=0, x1=900, y1=10)
    assert bbox_issues([("figure", outside)], [(100, 100), (100, 100)])[0].page_image == "page_images/page_001.png"
