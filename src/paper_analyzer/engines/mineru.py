"""MinerU adapter: runs `mineru-kit parse` and maps its JSON to RawResult. See docs/mineru-output.md."""

from __future__ import annotations

import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from paper_analyzer.config import EngineConfig
from paper_analyzer.engines.base import BlockType, Engine, EngineError, RawBlock, RawCaption, RawResult
from paper_analyzer.utils.coords import normalized_to_points

_BLOCK_TYPES: dict[str, BlockType] = {
    "image": "figure",
    "chart": "figure",
    "table": "table",
    "equation": "equation",
    "text": "text",
    "doc_title": "title",
    "paragraph_title": "title",
    "ref_text": "reference",
}
_LOG_TAIL_CHARS = 2000
_OUT_OF_MEMORY_RE = re.compile(r"OUT_OF_DEVICE_MEMORY|OUT_OF_MEMORY|out of memory|OutOfMemory", re.IGNORECASE)


@dataclass(frozen=True)
class _Route:
    """Where MinerU's small ONNX models and its llama.cpp VLM run."""

    onnx: str
    llama: str
    label: str


_CPU_ROUTE = _Route("cpu", "cpu", "cpu")
# Small GPUs can hold the VLM or the small models, but not always both.
_AUTO_ROUTES = (
    _Route("auto", "auto", "auto"),
    _Route("cpu", "vulkan", "small models on cpu, vlm on gpu"),
    _CPU_ROUTE,
)
# Routes that ran out of memory in this process. Finding that out again would cost minutes per PDF.
_sticky_routes_skipped = 0


def _inline_text(content: object, latex: list[str]) -> str:
    """Flatten a block's inline spans to text, collecting inline equations."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for span in content:
        if span.get("type") == "equation_inline":
            latex.append(span["content"])
            parts.append(f"${span['content']}$")
        else:
            parts.append(_inline_text(span.get("content"), latex))
    return "".join(parts)


def _block_from_json(block: dict, structured: dict | None, page: int, size: tuple[float, float]) -> RawBlock:
    def points(box: list[float]):
        return normalized_to_points(box, page, *size)

    raw = RawBlock(
        type=_BLOCK_TYPES.get(block["type"], "furniture"),
        page=page,
        bbox=points(block["bbox"]),
    )
    content = block.get("content")
    if raw.type == "equation":
        raw.latex = content
        raw.image_ref = block.get("image_path")
    elif raw.type in ("figure", "table"):
        for part in content:
            kind = part["type"]
            if kind.endswith("_caption"):
                raw.captions.append(RawCaption(text=_inline_text(part["content"], []), bbox=points(part["bbox"])))
            elif kind.endswith("_body"):
                raw.bbox = points(part["bbox"])
                raw.image_ref = part.get("image_path")
                if raw.type == "table":
                    raw.html = part.get("content") or None
        if raw.type == "table" and structured is not None:
            raw.markdown = structured.get("content") or None
    else:
        raw.text = _inline_text(content, raw.inline_latex)
    return raw


def parse_output(raw_dir: Path) -> tuple[list[RawBlock], list[tuple[float, float]], str]:
    """Read an unpacked mineru-kit zip. Returns blocks, page sizes and the Markdown."""
    middle = json.loads((raw_dir / "middle_json.json").read_text(encoding="utf-8"))
    structured = json.loads((raw_dir / "structured_content.json").read_text(encoding="utf-8"))
    version = str(middle.get("schema_version", ""))
    if not version.startswith("2."):
        raise EngineError(f"Unsupported MinerU middle JSON schema version: {version!r}")

    sizes = [(p["width_pt"], p["height_pt"]) for p in middle["extensions"]["docvortex_layout"]["pages"]]
    structured_pages = {page["page_idx"]: page["blocks"] for page in structured["pages"]}
    blocks = []
    for page in middle["pages"]:
        index = page["page_idx"]
        twins = structured_pages.get(index, [])
        for position, block in enumerate(page["blocks"]):
            twin = twins[position] if position < len(twins) else None
            if twin is not None and twin["type"] != block["type"]:
                twin = None
            blocks.append(_block_from_json(block, twin, index, sizes[index]))
    return blocks, sizes, (raw_dir / "markdown.md").read_text(encoding="utf-8")


def _detected_device(log: str, requested: str) -> str:
    """The device MinerU reports in its log, falling back to what was requested."""
    match = re.search(r"ONNX session ready: .*?providers=\[([^\]]*)\]", log)
    if match is None:
        return requested
    return "gpu (webgpu)" if "WebGpu" in match.group(1) else "cpu"


def _routes(device: str) -> list[_Route]:
    if device == "auto":
        return list(_AUTO_ROUTES)
    if device == "cpu":
        return [_CPU_ROUTE]
    return [_Route("gpu", "vulkan", "gpu")]  # cuda or mps was asked for explicitly, so no silent fallback


class MineruEngine(Engine):
    def __init__(self, config: EngineConfig) -> None:
        self.config = config

    def _command(self, pdf: Path, target: Path) -> list[str]:
        script = Path(sys.executable).with_name("mineru-kit")
        executable = str(script) if script.exists() else shutil.which("mineru-kit")
        if executable is None:
            raise EngineError("mineru-kit not found. Install MinerU in this environment: pip install 'mineru>=4,<5'")
        return [executable, "parse", str(pdf), "-o", str(target), "-f", "zip", "--tier", self.config.backend]

    def _run(self, pdf: Path, archive: Path, log_path: Path, route: _Route) -> tuple[int, str]:
        """One attempt. Returns the exit code and this attempt's log."""
        environment = {
            **os.environ,
            "MINERU_MODEL_ONNX_DEVICE": route.onnx,
            "MINERU_LLAMA_CPP_BACKEND": route.llama,
        }
        start = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"=== route: {route.label}\n")
            log_file.flush()
            try:
                completed = subprocess.run(
                    self._command(pdf, archive),
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    timeout=self.config.timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise EngineError(f"MinerU timed out after {self.config.timeout_seconds}s") from exc
        with log_path.open(encoding="utf-8", errors="replace") as log_file:
            log_file.seek(start)
            return completed.returncode, log_file.read()

    def convert(self, pdf: Path, workdir: Path) -> RawResult:
        global _sticky_routes_skipped

        workdir.mkdir(parents=True, exist_ok=True)
        archive = workdir / "mineru.zip"
        log_path = workdir / "mineru.log"
        routes = _routes(self.config.device)
        first = min(_sticky_routes_skipped, len(routes) - 1) if self.config.device == "auto" else 0
        notes: list[str] = []
        if first > 0:
            notes.append(f"Ran as {routes[first].label}: the GPU ran out of memory on an earlier PDF in this run")
        for index in range(first, len(routes)):
            route = routes[index]
            code, log = self._run(pdf, archive, log_path, route)
            if code == 0 and archive.is_file():
                break
            if _OUT_OF_MEMORY_RE.search(log) and index + 1 < len(routes):
                logger.warning("{}: GPU out of memory as {}, retrying as {}", pdf.name, route.label, routes[index + 1].label)
                notes.append(f"Ran out of GPU memory as {route.label}; retried as {routes[index + 1].label}")
                archive.unlink(missing_ok=True)
                if self.config.device == "auto":
                    _sticky_routes_skipped = index + 1
                continue
            raise EngineError(f"MinerU exited with code {code}:\n{log[-_LOG_TAIL_CHARS:]}")

        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(workdir)
        archive.unlink()

        blocks, sizes, markdown = parse_output(workdir)
        return RawResult(
            markdown=markdown,
            blocks=blocks,
            page_sizes=sizes,
            engine="mineru",
            engine_version=importlib.metadata.version("mineru"),
            backend=self.config.backend,
            device=route.label if notes else _detected_device(log, self.config.device),
            raw_dir=str(workdir),
            notes=notes,
        )
