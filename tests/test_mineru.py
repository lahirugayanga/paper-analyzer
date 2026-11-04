import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from paper_analyzer.config import EngineConfig
from paper_analyzer.engines import mineru
from paper_analyzer.engines.base import EngineError
from paper_analyzer.engines.mineru import _detected_device, parse_output


def _write(tmp_path, middle_pages, structured_pages, version="2.0"):
    layout = {"pages": [{"page_idx": 0, "width_pt": 600.0, "height_pt": 800.0}]}
    middle = {"schema_version": version, "pages": middle_pages, "extensions": {"docvortex_layout": layout}}
    (tmp_path / "middle_json.json").write_text(json.dumps(middle))
    (tmp_path / "structured_content.json").write_text(json.dumps({"pages": structured_pages}))
    (tmp_path / "markdown.md").write_text("# md\n")


def test_maps_blocks_and_converts_boxes(tmp_path):
    middle = [
        {
            "page_idx": 0,
            "blocks": [
                {"type": "header", "bbox": [0, 0, 1, 0.1], "content": [{"type": "text", "content": "H"}]},
                {
                    "type": "text",
                    "bbox": [0.1, 0.1, 0.5, 0.2],
                    "content": [
                        {"type": "text", "content": "Let "},
                        {"type": "equation_inline", "content": "x^2"},
                        {"type": "hyperlink", "url": "u", "content": [{"type": "text", "content": " link"}]},
                    ],
                },
                {"type": "equation", "bbox": [0.1, 0.3, 0.5, 0.4], "image_path": "images/e.jpg", "content": "E=mc^2"},
                {
                    "type": "chart",
                    "bbox": [0.1, 0.5, 0.5, 0.7],
                    "content": [
                        {"type": "chart_body", "bbox": [0.1, 0.5, 0.5, 0.6], "image_path": "images/c.jpg", "content": ""},
                        {
                            "type": "chart_caption",
                            "bbox": [0.1, 0.6, 0.5, 0.7],
                            "content": [{"type": "text", "content": "FIG. 1: x"}],
                        },
                    ],
                },
                {
                    "type": "table",
                    "bbox": [0.1, 0.7, 0.5, 0.9],
                    "content": [
                        {"type": "table_caption", "bbox": [0.1, 0.7, 0.5, 0.75], "content": [{"type": "text", "content": "TABLE I"}]},
                        {"type": "table_body", "bbox": [0.1, 0.75, 0.5, 0.9], "image_path": "images/t.jpg", "content": "<table></table>"},
                    ],
                },
            ],
        }
    ]
    structured = [
        {
            "page_idx": 0,
            "blocks": [
                {"type": "header"},
                {"type": "text"},
                {"type": "equation"},
                {"type": "chart"},
                {"type": "table", "content": "| a |\n| --- |"},
            ],
        }
    ]
    _write(tmp_path, middle, structured)
    blocks, sizes, markdown = parse_output(tmp_path)

    assert sizes == [(600.0, 800.0)]
    assert markdown == "# md\n"
    assert [b.type for b in blocks] == ["furniture", "text", "equation", "figure", "table"]
    text, equation, chart, table = blocks[1:]
    assert text.text == "Let $x^2$ link"
    assert text.inline_latex == ["x^2"]
    assert equation.latex == "E=mc^2"
    assert equation.image_ref == "images/e.jpg"
    assert (chart.bbox.x0, chart.bbox.y1) == pytest.approx((60.0, 480.0))  # the body, without its caption
    assert chart.image_ref == "images/c.jpg"
    assert chart.captions[0].text == "FIG. 1: x"
    assert chart.captions[0].bbox.y0 == pytest.approx(480.0)
    assert table.html == "<table></table>"
    assert table.markdown == "| a |\n| --- |"
    assert table.captions[0].text == "TABLE I"


class FakeMineru:
    """Stands in for subprocess.run: each outcome is "ok", "oom" or "crash"."""

    def __init__(self, source, outcomes):
        self.source = source
        self.outcomes = list(outcomes)
        self.routes = []

    def __call__(self, command, stdout, env, **kwargs):
        self.routes.append((env["MINERU_MODEL_ONNX_DEVICE"], env["MINERU_LLAMA_CPP_BACKEND"]))
        outcome = self.outcomes.pop(0)
        if outcome == "ok":
            stdout.write("ONNX session ready: kind=ocr, providers=['CPUExecutionProvider'], gpu=None\n")
            target = Path(command[command.index("-o") + 1])
            with zipfile.ZipFile(target, "w") as bundle:
                for path in self.source.iterdir():
                    bundle.write(path, path.name)
            return SimpleNamespace(returncode=0)
        stdout.write("vkAllocateMemory failed with VK_ERROR_OUT_OF_DEVICE_MEMORY\n" if outcome == "oom" else "boom\n")
        return SimpleNamespace(returncode=1)


@pytest.fixture
def engine_setup(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    _write(source, [], [])
    monkeypatch.setattr(mineru, "_sticky_routes_skipped", 0)
    monkeypatch.setattr(mineru.MineruEngine, "_command", lambda self, pdf, target: ["x", "-o", str(target)])

    def install(outcomes):
        fake = FakeMineru(source, outcomes)
        monkeypatch.setattr(mineru.subprocess, "run", fake)
        return fake

    return install, tmp_path / "work"


def test_gpu_out_of_memory_falls_back_and_is_recorded(engine_setup):
    install, work = engine_setup
    fake = install(["oom", "ok"])
    result = mineru.MineruEngine(EngineConfig(device="auto")).convert(Path("x.pdf"), work)
    assert fake.routes == [("auto", "auto"), ("cpu", "vulkan")]
    assert result.device == "small models on cpu, vlm on gpu"
    assert "Ran out of GPU memory" in result.notes[0]
    assert "VK_ERROR" in (work / "mineru.log").read_text()


def test_fallback_reaches_full_cpu(engine_setup):
    install, work = engine_setup
    fake = install(["oom", "oom", "ok"])
    result = mineru.MineruEngine(EngineConfig(device="auto")).convert(Path("x.pdf"), work)
    assert fake.routes[-1] == ("cpu", "cpu")
    assert result.device == "cpu"


def test_later_pdfs_start_on_the_route_that_worked(engine_setup):
    install, work = engine_setup
    install(["oom", "ok"])
    mineru.MineruEngine(EngineConfig(device="auto")).convert(Path("a.pdf"), work)
    fake = install(["ok"])
    result = mineru.MineruEngine(EngineConfig(device="auto")).convert(Path("b.pdf"), work)
    assert fake.routes == [("cpu", "vulkan")]
    assert "earlier PDF" in result.notes[0]


def test_other_crashes_do_not_retry(engine_setup):
    install, work = engine_setup
    fake = install(["crash"])
    with pytest.raises(EngineError, match="boom"):
        mineru.MineruEngine(EngineConfig(device="auto")).convert(Path("x.pdf"), work)
    assert len(fake.routes) == 1


def test_explicit_gpu_does_not_fall_back(engine_setup):
    install, work = engine_setup
    fake = install(["oom"])
    with pytest.raises(EngineError, match="OUT_OF_DEVICE_MEMORY"):
        mineru.MineruEngine(EngineConfig(device="cuda")).convert(Path("x.pdf"), work)
    assert fake.routes == [("gpu", "vulkan")]


def test_explicit_cpu_pins_both_models(engine_setup):
    install, work = engine_setup
    fake = install(["ok"])
    mineru.MineruEngine(EngineConfig(device="cpu")).convert(Path("x.pdf"), work)
    assert fake.routes == [("cpu", "cpu")]


def test_unknown_schema_version_fails_loudly(tmp_path):
    _write(tmp_path, [], [], version="3.0")
    with pytest.raises(EngineError, match="schema version"):
        parse_output(tmp_path)


def test_device_detection_from_log():
    webgpu = "ONNX session ready: kind=ocr, providers=['WebGpuExecutionProvider', 'CPUExecutionProvider'], gpu=x"
    cpu = "ONNX session ready: kind=ocr, providers=['CPUExecutionProvider'], gpu=None"
    assert _detected_device(webgpu, "auto") == "gpu (webgpu)"
    assert _detected_device(cpu, "auto") == "cpu"
    assert _detected_device("nothing", "auto") == "auto"
