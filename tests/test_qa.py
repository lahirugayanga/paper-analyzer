from paper_analyzer.models import BBox, Caption, Equation, Figure, Table
from paper_analyzer.qa.checks import (
    bbox_issues,
    caption_issues,
    equation_issues,
    missed_figure_issues,
    numbering_issues,
    parse_number,
    references_in_text,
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
