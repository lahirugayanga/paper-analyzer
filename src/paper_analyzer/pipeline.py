"""process_pdf: one PDF, end to end."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from paper_analyzer.config import Settings
from paper_analyzer.models import Document


@dataclass
class ProcessResult:
    pdf: Path
    output_dir: Path
    status: Literal["done", "skipped", "failed"]
    seconds: float = 0.0
    document: Document | None = None
    error_path: Path | None = None


def process_pdf(pdf: Path, output_dir: Path, settings: Settings, force: bool = False) -> ProcessResult:
    raise NotImplementedError("pipeline is built in phase 6")
