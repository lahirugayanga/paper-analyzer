"""Full pipeline on real PDFs. Slow: run with `pytest -m slow`. Needs MinerU's models and the fixtures."""

import json
from pathlib import Path

import pytest
from PIL import Image

from paper_analyzer.config import Settings
from paper_analyzer.pipeline import process_pdf
from paper_analyzer.scanner import plan_scan

FIXTURES = Path(__file__).parent / "fixtures"
NAMES = ["multi_panel", "raster_images", "heavy_math", "vector_plots", "scanned_report"]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    """Each fixture processed once, with overlays. Figures are read back from the files written."""
    root = tmp_path_factory.mktemp("analyzed")
    results = {}
    for name in NAMES:
        pdf = FIXTURES / f"{name}.pdf"
        if not pdf.exists():
            pytest.skip(f"{pdf} missing: run python scripts/fetch_fixtures.py")
        results[name] = process_pdf(pdf, root / name, Settings(debug=True))
    return results


@pytest.mark.parametrize("name", NAMES)
def test_output_files_exist(outputs, name):
    result = outputs[name]
    assert result.status == "done", result.error_path
    out = result.output_dir
    for path in (f"{name}.md", "metadata.json", "qa_report.json", "figures/figures.json", "tables/tables.json", "equations/equations.json"):
        assert (out / path).is_file(), path
    assert not (out / "error.json").exists()
    assert (out / "engine_raw" / "middle_json.json").is_file()
    assert (out / "pages" / "page_000.png").is_file()


@pytest.mark.parametrize("name", NAMES)
def test_every_figure_has_its_png_and_vector_kinds_have_pdf(outputs, name):
    out = outputs[name].output_dir
    for figure in json.loads((out / "figures" / "figures.json").read_text()):
        assert (out / figure["image_path"]).stat().st_size > 0
        if figure["kind"] in ("vector", "mixed"):
            assert (out / figure["vector_path"]).stat().st_size > 0
        for panel in figure["panels"]:
            assert (out / panel["image_path"]).stat().st_size > 0


@pytest.mark.parametrize("name", NAMES)
def test_qa_has_no_errors(outputs, name):
    errors = [issue for issue in json.loads((outputs[name].output_dir / "qa_report.json").read_text()) if issue["severity"] == "error"]
    assert errors == []


@pytest.mark.parametrize("name", NAMES)
def test_markdown_links_resolve(outputs, name):
    out = outputs[name].output_dir
    markdown = (out / f"{name}.md").read_text()
    import re

    for link in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", markdown):
        assert (out / link).exists(), link


def test_crops_are_300_dpi(outputs):
    out = outputs["multi_panel"].output_dir
    figure = json.loads((out / "figures" / "figures.json").read_text())[0]
    box = figure["bbox"]
    with Image.open(out / figure["image_path"]) as image:
        expected = (box["x1"] - box["x0"] + 8) * 300 / 72  # plus padding on both sides
        assert image.width == pytest.approx(expected, abs=8)


def test_multi_panel_figures_are_merged_and_linked(outputs):
    document = outputs["multi_panel"].document
    assert [figure.caption.number for figure in document.figures] == ["1", "2", "3", "4", "5", "6", "7"]
    assert all(figure.caption.source == "layout" for figure in document.figures)
    assert [panel.letter for panel in document.figures[2].panels] == ["a", "b", "c", "d"]
    assert document.tables[0].caption.number == "I"
    assert document.tables[0].html


def test_markdown_has_one_image_per_figure(outputs):
    out = outputs["multi_panel"].output_dir
    markdown = (out / "multi_panel.md").read_text()
    assert "images/page_" not in markdown.replace("page_images/page_", "")  # no engine image links are left
    assert markdown.count("figures/fig_0002.png") == 1
    assert "![Figure 2](figures/fig_0002.png)\n\nFIG. 2:" in markdown


def test_raster_kinds(outputs):
    kinds = {figure.caption.number: figure.kind for figure in outputs["raster_images"].document.figures}
    assert kinds["3"] == "raster"


def test_vector_kinds(outputs):
    figures = outputs["vector_plots"].document.figures
    assert figures
    assert all(figure.vector_path for figure in figures if figure.kind == "vector")
    assert any(figure.kind == "vector" for figure in figures)


def test_scanned_report(outputs):
    document = outputs["scanned_report"].document
    assert {figure.kind for figure in document.figures} == {"scanned"}
    assert [figure.caption.number for figure in document.figures if figure.caption] == ["1", "2", "3"]
    assert any(issue.code == "CAPTION_LINKED_BY_ORDER" for issue in document.qa)
    assert sum(equation.display for equation in document.equations) > 30


def test_heavy_math_keeps_quantum_notation(outputs):
    document = outputs["heavy_math"].document
    latex = " ".join(equation.latex for equation in document.equations)
    for token in (r"\dagger", r"\otimes", r"\rangle", r"\tilde"):
        assert token in latex, token
    assert sum(equation.display for equation in document.equations) >= 60
    assert all(equation.image_path for equation in document.equations if equation.display)
    assert all(equation.compiles is not None for equation in document.equations if equation.display)


def test_second_run_is_skipped_by_hash(outputs):
    result = outputs["multi_panel"]
    again = process_pdf(result.pdf, result.output_dir, Settings())
    assert again.status == "skipped"


def test_scanner_sees_finished_output_as_done(outputs, tmp_path):
    # plan_scan reads the same metadata the pipeline wrote
    result = outputs["multi_panel"]
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "multi_panel.pdf").write_bytes(result.pdf.read_bytes())
    root = tmp_path / "root"
    root.mkdir()
    (root / "multi_panel").symlink_to(result.output_dir)
    assert len(plan_scan(papers, root).done) == 1
