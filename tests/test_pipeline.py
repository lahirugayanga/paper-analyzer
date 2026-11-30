"""The pipeline's control flow, with a fake engine: error isolation, skip-by-hash, atomic output."""

import json

import pymupdf
import pytest
from PIL import Image

from paper_analyzer import pipeline
from paper_analyzer.config import PagesConfig, Settings
from paper_analyzer.engines.base import Engine, EngineError, RawBlock, RawCaption, RawResult
from paper_analyzer.models import BBox


def make_pdf(path, text="Hello"):
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 50), text)
    shape = page.new_shape()
    for i in range(8):
        shape.draw_line((100, 100 + i * 25), (400, 100 + i * 25))
    shape.finish(color=(0, 0, 0))
    shape.commit()
    doc.save(path)
    doc.close()
    return path


FIGURE_BOX = BBox(page=0, x0=95, y0=95, x1=405, y1=285)


class FakeEngine(Engine):
    def __init__(self, blocks=None, markdown=None, error=None):
        self.blocks = blocks
        self.markdown = markdown
        self.error = error
        self.calls = 0

    def convert(self, pdf, workdir):
        self.calls += 1
        workdir.mkdir(parents=True, exist_ok=True)
        (workdir / "mineru.log").write_text("log")
        if self.error:
            raise self.error
        caption = RawCaption(text="FIG. 1: Lines.", bbox=BBox(page=0, x0=95, y0=290, x1=405, y1=310))
        blocks = self.blocks
        if blocks is None:
            blocks = [
                RawBlock(type="figure", page=0, bbox=FIGURE_BOX, image_ref="images/a.jpg", captions=[caption]),
                RawBlock(type="text", page=0, bbox=BBox(page=0, x0=50, y0=400, x1=500, y1=450), text="See Fig. 1.", inline_latex=["x"]),
                RawBlock(type="equation", page=0, bbox=BBox(page=0, x0=100, y0=500, x1=300, y1=540), latex="E=mc^2"),
                RawBlock(
                    type="table",
                    page=0,
                    bbox=BBox(page=0, x0=100, y0=560, x1=300, y1=620),
                    html="<table></table>",
                    markdown="| a |",
                    captions=[RawCaption(text="TABLE I: T.", bbox=BBox(page=0, x0=100, y0=545, x1=300, y1=558))],
                ),
            ]
        markdown = self.markdown or "# T\n\n![](images/a.jpg)\n\nFIG. 1: Lines.\n\nSee Fig. 1.\n\nTABLE I: T.\n\n| a |\n"
        return RawResult(
            markdown=markdown,
            blocks=blocks,
            page_sizes=[(612.0, 792.0)],
            engine="fake",
            engine_version="1",
            backend="standard",
            device="cpu",
            raw_dir=str(workdir),
        )


@pytest.fixture
def run(tmp_path, monkeypatch):
    def _run(engine, name="paper", force=False, settings=None, pdf=None):
        monkeypatch.setattr(pipeline, "get_engine", lambda s: engine)
        pdf = pdf or make_pdf(tmp_path / f"{name}.pdf")
        return pipeline.process_pdf(pdf, tmp_path / "out" / name, settings or Settings(), force=force)

    return _run


def test_writes_the_documented_layout(run):
    result = run(FakeEngine())
    assert result.status == "done"
    out = result.output_dir
    for path in (
        "paper.md",
        "metadata.json",
        "qa_report.json",
        "figures/fig_0001.png",
        "figures/fig_0001.pdf",
        "figures/figures.json",
        "tables/table_0001.png",
        "tables/tables.json",
        "equations/eq_0002.png",
        "equations/equations.json",
        "page_images/page_000.png",
        "engine_raw/mineru.log",
    ):
        assert (out / path).is_file(), path
    assert not (out / "pages").exists()  # only with debug

    metadata = json.loads((out / "metadata.json").read_text())
    assert metadata["pages"] == 1
    assert metadata["engine"] == "fake"
    assert {"pypdfium2", "pdfplumber"} <= set(metadata["tool_versions"])
    assert metadata["timings_seconds"]["total"] >= 0

    document = result.document
    assert document.figures[0].kind == "vector"
    assert document.figures[0].caption.number == "1"
    assert document.tables[0].caption.number == "I"
    assert "![Figure 1](figures/fig_0001.png)\n\nFIG. 1: Lines." in (out / "paper.md").read_text()

    figures = json.loads((out / "figures" / "figures.json").read_text())
    assert figures[0]["image_path"] == "figures/fig_0001.png"  # relative to the paper's folder


def test_debug_renders_overlays(run):
    result = run(FakeEngine(), settings=Settings(debug=True))
    assert (result.output_dir / "pages" / "page_000.png").is_file()


def test_saves_clean_page_images_and_links_them(run):
    result = run(FakeEngine())
    out = result.output_dir
    with Image.open(out / "page_images" / "page_000.png") as image:
        assert image.size == (1700, 2200)  # 612 x 792 pt at 200 dpi
    assert (out / "paper.md").read_text().startswith("<!-- page image: page_images/page_000.png -->\n\n# T")
    assert not (out / "pages").exists()  # the annotated renders stay separate


def test_page_images_follow_the_configured_dpi(run):
    result = run(FakeEngine(), settings=Settings(pages=PagesConfig(dpi=100)))
    with Image.open(result.output_dir / "page_images" / "page_000.png") as image:
        assert image.size == (850, 1100)


def test_page_images_can_be_turned_off(run):
    result = run(FakeEngine(), settings=Settings(pages=PagesConfig(save_images=False)))
    assert not (result.output_dir / "page_images").exists()
    assert "page image" not in (result.output_dir / "paper.md").read_text()


def two_page_pdf(path):
    doc = pymupdf.open()
    doc.new_page(width=612, height=792)
    doc.new_page(width=612, height=792).insert_text((50, 50), "This page has words")
    doc.save(path)
    doc.close()
    return path


def misread_engine():
    box = BBox(page=1, x0=50, y0=100, x1=500, y1=150)
    block = RawBlock(type="text", page=1, bbox=box, text="Value $N$ here.", inline_latex=[r"\mathrm{TXG}"])
    return FakeEngine(blocks=[block], markdown="# T\n\nValue $N$ here.\n")


def test_qa_issues_and_equations_point_at_their_pages(run, tmp_path):
    result = run(misread_engine(), pdf=two_page_pdf(tmp_path / "paper.pdf"))
    equation = result.document.equations[0]
    assert equation.page == 1
    issue = next(item for item in result.document.qa if item.code == "EQUATION_UNKNOWN_SYMBOL")
    assert issue.ref == equation.id
    assert issue.page_image == "page_images/page_001.png"
    saved = json.loads((result.output_dir / "qa_report.json").read_text())
    linked = [item["page_image"] for item in saved if item["page_image"]]
    assert "page_images/page_001.png" in linked
    assert all((result.output_dir / path).is_file() for path in linked)


def test_qa_names_no_page_image_when_images_are_off(run, tmp_path):
    settings = Settings(pages=PagesConfig(save_images=False))
    result = run(misread_engine(), settings=settings, pdf=two_page_pdf(tmp_path / "paper.pdf"))
    assert any(item.code == "EQUATION_UNKNOWN_SYMBOL" for item in result.document.qa)
    assert all(item.page_image is None for item in result.document.qa)


def test_engine_failure_writes_error_json_and_leaves_no_partial_folder(run, tmp_path):
    result = run(FakeEngine(error=EngineError("model exploded")))
    assert result.status == "failed"
    error = json.loads(result.error_path.read_text())
    assert "model exploded" in error["error"]
    assert "Traceback" in error["traceback"]
    assert [path.name for path in (tmp_path / "out").iterdir()] == ["paper"]  # no .partial folder
    assert [path.name for path in (tmp_path / "out" / "paper").iterdir()] == ["error.json"]


def test_corrupt_pdf_fails_without_raising(run, tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"this is not a pdf")
    result = run(FakeEngine(), name="bad", pdf=bad)
    assert result.status == "failed"
    assert result.error_path.is_file()


def test_skip_by_hash_and_force(run, tmp_path):
    engine = FakeEngine()
    pdf = make_pdf(tmp_path / "paper.pdf")
    assert run(engine, pdf=pdf).status == "done"
    assert run(engine, pdf=pdf).status == "skipped"
    assert engine.calls == 1
    assert run(engine, pdf=pdf, force=True).status == "done"
    assert engine.calls == 2
    make_pdf(pdf, text="Changed content")
    assert run(engine, pdf=pdf).status == "done"
    assert engine.calls == 3


def test_failed_reprocess_keeps_the_previous_good_output(run, tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf")
    run(FakeEngine(), pdf=pdf)
    result = run(FakeEngine(error=EngineError("boom")), pdf=pdf, force=True)
    assert result.status == "failed"
    assert (result.output_dir / "paper.md").is_file()
    assert (result.output_dir / "error.json").is_file()


def test_success_clears_an_earlier_error(run, tmp_path):
    pdf = make_pdf(tmp_path / "paper.pdf")
    run(FakeEngine(error=EngineError("boom")), pdf=pdf)
    result = run(FakeEngine(), pdf=pdf)
    assert result.status == "done"
    assert not (result.output_dir / "error.json").exists()


def test_interrupt_removes_partial_output_and_propagates(run, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run(FakeEngine(error=KeyboardInterrupt()))
    assert not list((tmp_path / "out").glob(".*"))
    assert not (tmp_path / "out" / "paper").exists()


def test_stale_partial_folder_is_cleaned_up(run, tmp_path):
    stale = tmp_path / "out" / ".paper.partial-99999"
    stale.mkdir(parents=True)
    (stale / "junk").write_text("x")
    run(FakeEngine())
    assert not stale.exists()


def test_box_outside_the_page_is_flagged_and_dropped(run):
    outside = RawBlock(type="figure", page=0, bbox=BBox(page=0, x0=0, y0=0, x1=900, y1=100), image_ref="images/a.jpg")
    result = run(FakeEngine(blocks=[outside], markdown="# T\n\n![](images/a.jpg)\n"))
    assert result.status == "done"
    assert any(issue.code == "BBOX_OUT_OF_PAGE" and issue.severity == "error" for issue in result.document.qa)


def test_engine_miss_is_recovered_from_drawings_and_flagged(run):
    result = run(FakeEngine(blocks=[], markdown="# T\n"))
    assert len(result.document.figures) == 1
    assert result.document.figures[0].kind == "vector"
    assert any(issue.code == "FIGURE_FROM_FALLBACK" for issue in result.document.qa)
    assert any(issue.code == "FIGURE_NOT_PLACED" for issue in result.document.qa)
    assert "figures/fig_0001.png" in (result.output_dir / "paper.md").read_text()
