import shutil

import pymupdf
import pytest

from paper_analyzer.config import EquationsConfig
from paper_analyzer.engines.base import RawBlock
from paper_analyzer.extract.equations import _results_from_log, check_latex, collect_equations
from paper_analyzer.models import BBox, Equation
from paper_analyzer.pdf import open_pdf


def display(index, latex):
    return Equation(id=f"eq_{index}", bbox=None, latex=latex, display=True, image_path=None, compiles=None)


def test_collects_display_with_crops_and_inline_without(tmp_path):
    doc = pymupdf.open()
    doc.new_page()
    blocks = [
        RawBlock(type="text", page=0, bbox=BBox(page=0, x0=0, y0=0, x1=1, y1=1), text="$a$", inline_latex=["a", "b"]),
        RawBlock(type="equation", page=0, bbox=BBox(page=0, x0=50, y0=50, x1=200, y1=90), latex="E=mc^2"),
    ]
    equations = collect_equations(blocks, open_pdf(doc.tobytes()), tmp_path, EquationsConfig())
    assert [(e.id, e.display, e.latex) for e in equations] == [
        ("eq_0001", False, "a"),
        ("eq_0002", False, "b"),
        ("eq_0003", True, "E=mc^2"),
    ]
    assert equations[0].image_path is None
    assert equations[2].image_path == "equations/eq_0003.png"
    assert (tmp_path / "equations" / "eq_0003.png").stat().st_size > 0


def test_crops_can_be_disabled(tmp_path):
    doc = pymupdf.open()
    doc.new_page()
    block = RawBlock(type="equation", page=0, bbox=BBox(page=0, x0=50, y0=50, x1=200, y1=90), latex="x")
    [equation] = collect_equations([block], open_pdf(doc.tobytes()), tmp_path, EquationsConfig(crop_display=False))
    assert equation.image_path is None
    assert not (tmp_path / "equations").exists()


def test_log_parsing_marks_failures_and_unreached():
    log = "EQCHECK:0:\nok\nEQCHECK:1:\n! Undefined control sequence.\nEQCHECK:2:\nok\n"
    assert _results_from_log(log, 4) == [True, False, True, None]


def test_check_without_pdflatex_leaves_none(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    equation = display(0, "x")
    check_latex([equation])
    assert equation.compiles is None


@pytest.mark.skipif(shutil.which("pdflatex") is None, reason="pdflatex not installed")
def test_real_compile_finds_the_broken_equation():
    good = display(0, r"\sum_{j=1}^N \alpha_j \left| u_j \right\rangle \tag{3}")
    broken = display(1, r"\notacommand{x} + 1")
    aligned = display(2, r"\begin{align} a &= b \\ c &= d \end{align}")
    after = display(3, r"A^{\dagger} \otimes \hat{H}")
    check_latex([good, broken, aligned, after])
    assert (good.compiles, broken.compiles, aligned.compiles, after.compiles) == (True, False, True, True)
