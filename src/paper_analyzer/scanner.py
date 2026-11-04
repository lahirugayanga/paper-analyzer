"""Find PDFs under PAPERS_DIR, decide where their output goes, and which are already done."""

from __future__ import annotations

import fnmatch
import json
import os
from dataclasses import dataclass
from pathlib import Path

from paper_analyzer.utils.hashing import sha256_file
from paper_analyzer.utils.naming import sanitize_name, with_hash_suffix

DEFAULT_OUTPUT_NAME = "_analyzed"
_SKIP_PATTERNS = ("~$*", "*.part", "*.crdownload")


@dataclass
class PdfJob:
    pdf: Path
    output_dir: Path
    sha256: str
    done: bool


@dataclass
class ScanPlan:
    jobs: list[PdfJob]

    @property
    def new(self) -> list[PdfJob]:
        return [job for job in self.jobs if not job.done]

    @property
    def done(self) -> list[PdfJob]:
        return [job for job in self.jobs if job.done]


def default_output_root(papers_dir: Path) -> Path:
    return papers_dir / DEFAULT_OUTPUT_NAME


def is_candidate(path: Path) -> bool:
    """True if the file name looks like a complete, visible PDF."""
    name = path.name
    if name.startswith("."):
        return False
    lowered = name.lower()
    if any(fnmatch.fnmatchcase(lowered, pattern) for pattern in _SKIP_PATTERNS):
        return False
    return lowered.endswith(".pdf")


def is_inside(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def find_pdfs(papers_dir: Path, output_root: Path, recursive: bool = False) -> list[Path]:
    """PDFs under papers_dir, sorted. The output folder and hidden folders are never entered."""
    found: list[Path] = []
    for root, dirs, files in os.walk(papers_dir):
        root_path = Path(root)
        if recursive:
            dirs[:] = sorted(
                d
                for d in dirs
                if not d.startswith(".")
                and d != DEFAULT_OUTPUT_NAME
                and not is_inside(root_path / d, output_root)
            )
        else:
            dirs[:] = []
        found.extend(root_path / name for name in files if is_candidate(root_path / name))
    return sorted(path for path in found if path.is_file())


def read_metadata(output_dir: Path) -> dict | None:
    try:
        return json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def assign_output_dir(pdf: Path, papers_dir: Path, output_root: Path, taken: set[str]) -> Path:
    """Output folder for one PDF. taken holds the casefolded folders assigned so far."""
    parent = output_root / pdf.parent.relative_to(papers_dir)
    name = sanitize_name(pdf.stem)
    candidate = parent / name
    metadata = read_metadata(candidate)
    owned_by_other = metadata is not None and Path(metadata.get("source", pdf.name)).name != pdf.name
    if str(candidate).casefold() in taken or owned_by_other:
        candidate = parent / with_hash_suffix(name, pdf.name)
    taken.add(str(candidate).casefold())
    return candidate


def output_dir_for_pdf(pdf: Path, output_root: Path | None = None) -> Path:
    """Output folder for a single PDF, reusing the folder of an earlier (possibly recursive) run."""
    if output_root is not None:
        return assign_output_dir(pdf, pdf.parent, output_root, set())
    for ancestor in pdf.parents:
        candidate = assign_output_dir(pdf, ancestor, default_output_root(ancestor), set())
        if (candidate / "metadata.json").is_file():
            return candidate
    return assign_output_dir(pdf, pdf.parent, default_output_root(pdf.parent), set())


def is_processed(output_dir: Path, sha256: str) -> bool:
    metadata = read_metadata(output_dir)
    return metadata is not None and metadata.get("sha256") == sha256


def plan_scan(papers_dir: Path, output_root: Path, recursive: bool = False) -> ScanPlan:
    jobs: list[PdfJob] = []
    taken: set[str] = set()
    for pdf in find_pdfs(papers_dir, output_root, recursive):
        output_dir = assign_output_dir(pdf, papers_dir, output_root, taken)
        sha256 = sha256_file(pdf)
        jobs.append(PdfJob(pdf, output_dir, sha256, is_processed(output_dir, sha256)))
    return ScanPlan(jobs)
