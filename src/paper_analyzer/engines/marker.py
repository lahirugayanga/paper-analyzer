"""Placeholder for a Marker engine. Marker must not share an environment with MinerU."""

from __future__ import annotations

from pathlib import Path

from paper_analyzer.engines.base import Engine, EngineError, RawResult


class MarkerEngine(Engine):
    def convert(self, pdf: Path, workdir: Path) -> RawResult:
        raise EngineError("The Marker engine is not implemented")
