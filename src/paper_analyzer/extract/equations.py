"""Equations: LaTeX from the engine, crops of display equations, an optional pdflatex check."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from loguru import logger

from paper_analyzer.config import EquationsConfig
from paper_analyzer.engines.base import RawBlock
from paper_analyzer.extract.figures.crop import crop_png
from paper_analyzer.models import Equation
from paper_analyzer.pdf import Document
from paper_analyzer.utils.naming import item_id

_CROP_DPI = 300
_CROP_PADDING_PT = 2.0
_LATEX_TIMEOUT_S = 120
_MAX_PASSES = 5
_MARKER = "EQCHECK"
_PREAMBLE = r"""\documentclass{article}
\usepackage{amsmath,amssymb,amsfonts,mathrsfs,bm}
\begin{document}
"""
_OWN_MATH_ENV = re.compile(r"^\s*\\begin\{(align|gather|multline|flalign|equation|eqnarray)\*?\}")


def collect_equations(
    blocks: list[RawBlock], doc: Document, out_dir: Path, config: EquationsConfig, prefix: str = "equations"
) -> list[Equation]:
    """Display equations (with crops) and inline equations, in reading order."""
    equations: list[Equation] = []
    for block in blocks:
        if block.type == "equation" and block.latex:
            equation_id = item_id("eq", len(equations) + 1)
            image_path = None
            if config.crop_display:
                image_path = f"{prefix}/{equation_id}.png"
                crop_png(doc[block.page], block.bbox, out_dir / image_path, _CROP_DPI, _CROP_PADDING_PT)
            equations.append(
                Equation(id=equation_id, bbox=block.bbox, latex=block.latex, display=True, page=block.page, image_path=image_path, compiles=None)
            )
        else:
            for latex in block.inline_latex:
                equation_id = item_id("eq", len(equations) + 1)
                equations.append(Equation(id=equation_id, bbox=None, latex=latex, display=False, page=block.page, image_path=None, compiles=None))
    return equations


def _wrap(latex: str) -> str:
    return latex if _OWN_MATH_ENV.match(latex) else f"\\[\n{latex}\n\\]"


def _build_document(equations: list[Equation]) -> str:
    parts = [_PREAMBLE]
    for index, equation in enumerate(equations):
        parts.append(f"\\typeout{{{_MARKER}:{index}:}}\n{_wrap(equation.latex)}\n\\clearpage\n")
    parts.append(f"\\typeout{{{_MARKER}:END:}}\n\\end{{document}}\n")
    return "".join(parts)


def _results_from_log(log: str, count: int) -> list[bool | None]:
    """Which equations compiled, from the log. An equation the run never reached stays None."""
    results: list[bool | None] = [None] * count
    pieces = re.split(rf"{_MARKER}:(\d+|END):", log)
    # re.split yields [before, id0, section0, id1, section1, ...]
    for marker, section in zip(pieces[1::2], pieces[2::2]):
        if marker == "END":
            continue
        results[int(marker)] = not re.search(r"^!", section, re.MULTILINE)
    return results


def _compile(executable: str, equations: list[Equation]) -> str:
    """Compile equations in one document and return the log."""
    # The LaTeX comes from untrusted PDFs: no shell escape, no file access outside the work folder.
    environment = {**os.environ, "openin_any": "p", "openout_any": "p", "shell_escape": "f"}
    with tempfile.TemporaryDirectory(prefix="paper-analyzer-latex-") as temp:
        source = Path(temp) / "equations.tex"
        source.write_text(_build_document(equations), encoding="utf-8")
        completed = subprocess.run(
            [executable, "-interaction=nonstopmode", "-no-shell-escape", source.name],
            cwd=temp,
            env=environment,
            capture_output=True,
            timeout=_LATEX_TIMEOUT_S,
            check=False,
        )
        log_path = source.with_suffix(".log")
        if log_path.exists():
            return log_path.read_text(encoding="utf-8", errors="replace")
        return completed.stdout.decode("utf-8", errors="replace")


def check_latex(equations: list[Equation]) -> None:
    """Set .compiles on display equations by compiling them in one document. Never raises."""
    remaining = [equation for equation in equations if equation.display]
    executable = shutil.which("pdflatex")
    if not remaining or executable is None:
        return
    # A broken equation can derail the run, leaving later ones unreached. Compile those again.
    for _ in range(_MAX_PASSES):
        try:
            log = _compile(executable, remaining)
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning("LaTeX check stopped: {}", exc)
            return
        results = _results_from_log(log, len(remaining))
        for equation, compiles in zip(remaining, results):
            equation.compiles = compiles
        unreached = [equation for equation in remaining if equation.compiles is None]
        if not unreached or len(unreached) == len(remaining):
            return
        remaining = unreached
