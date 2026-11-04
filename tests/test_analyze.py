from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from PIL import Image
from test_pipeline import FakeEngine, make_pdf

from paper_analyzer import pipeline
from paper_analyzer.analyze import client as client_module
from paper_analyzer.analyze import summarize, vision
from paper_analyzer.analyze.client import AnalysisRefused, ask
from paper_analyzer.config import AnalysisConfig, Settings
from paper_analyzer.models import BBox, Figure


class FakeStream:
    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_final_message(self):
        return self.response


class FakeClient:
    def __init__(self, text="A plot.", stop_reason="end_turn", error=None):
        self.calls = []
        self.text = text
        self.stop_reason = stop_reason
        self.error = error
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        block = SimpleNamespace(type="text", text=self.text)
        return FakeStream(SimpleNamespace(stop_reason=self.stop_reason, content=[block]))


def make_figure(tmp_path, caption=None):
    (tmp_path / "figures").mkdir(exist_ok=True)
    Image.new("RGB", (3000, 1000), "white").save(tmp_path / "figures" / "fig_0001.png")
    return Figure(
        id="fig_0001",
        bbox=BBox(page=0, x0=0, y0=0, x1=10, y1=10),
        kind="vector",
        image_path="figures/fig_0001.png",
        vector_path=None,
        caption=caption,
    )


def status_error(cls, status):
    response = httpx2.Response(status, request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages"))
    return cls("boom", response=response, body=None)


def test_no_key_skips_cleanly(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    figure = make_figure(tmp_path)
    issues = vision.describe_figures([figure], tmp_path, AnalysisConfig(enabled=True))
    assert [issue.code for issue in issues] == ["ANALYSIS_SKIPPED"]
    assert figure.description is None

    (tmp_path / "p.md").write_text("paper")
    issues = summarize.summarize_markdown(tmp_path / "p.md", tmp_path / "analysis.md", AnalysisConfig(enabled=True))
    assert [issue.code for issue in issues] == ["ANALYSIS_SKIPPED"]
    assert not (tmp_path / "analysis.md").exists()


def test_description_is_stored_and_image_sent_downscaled(tmp_path, monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(vision, "get_client", lambda: fake)
    figure = make_figure(tmp_path)
    assert vision.describe_figures([figure], tmp_path, AnalysisConfig()) == []
    assert figure.description == "A plot."
    call = fake.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    image_block = call["messages"][0]["content"][0]
    assert image_block["source"]["media_type"] == "image/png"


def test_encode_image_respects_the_edge_limit(tmp_path):
    figure = make_figure(tmp_path)
    data, _ = vision.encode_image(tmp_path / figure.image_path)
    import base64
    import io

    with Image.open(io.BytesIO(base64.b64decode(data))) as image:
        assert max(image.size) <= 1568


def test_transient_error_flags_the_figure_and_continues(tmp_path, monkeypatch):
    fake = FakeClient(error=status_error(anthropic.RateLimitError, 429))
    monkeypatch.setattr(vision, "get_client", lambda: fake)
    figures = [make_figure(tmp_path), make_figure(tmp_path)]
    issues = vision.describe_figures(figures, tmp_path, AnalysisConfig())
    assert [issue.code for issue in issues] == ["ANALYSIS_FAILED", "ANALYSIS_FAILED"]
    assert len(fake.calls) == 2


def test_auth_error_stops_after_one_attempt(tmp_path, monkeypatch):
    fake = FakeClient(error=status_error(anthropic.AuthenticationError, 401))
    monkeypatch.setattr(vision, "get_client", lambda: fake)
    issues = vision.describe_figures([make_figure(tmp_path), make_figure(tmp_path)], tmp_path, AnalysisConfig())
    assert len(issues) == 1
    assert len(fake.calls) == 1


def test_summary_is_written(tmp_path, monkeypatch):
    fake = FakeClient(text="# Summary")
    monkeypatch.setattr(summarize, "get_client", lambda: fake)
    (tmp_path / "p.md").write_text("the whole paper")
    assert summarize.summarize_markdown(tmp_path / "p.md", tmp_path / "analysis.md", AnalysisConfig()) == []
    assert (tmp_path / "analysis.md").read_text() == "# Summary\n"
    assert fake.calls[0]["messages"][0]["content"][0]["text"] == "the whole paper"  # not truncated


def test_fallbacks_only_for_models_that_accept_them():
    fake = FakeClient()
    ask(fake, "claude-sonnet-5-5", "s", [])
    assert fake.calls[-1]["fallbacks"] == "default"
    assert fake.calls[-1]["betas"] == ["server-side-fallback-2026-07-01"]
    ask(fake, "claude-haiku-5-5", "s", [])
    assert "fallbacks" not in fake.calls[-1]


def test_refusal_raises_instead_of_returning_empty():
    with pytest.raises(AnalysisRefused):
        ask(FakeClient(stop_reason="refusal"), "claude-sonnet-5-5", "s", [])


def test_get_client_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert client_module.get_client() is None


def test_pipeline_with_analysis_on_but_no_key_still_succeeds(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(pipeline, "get_engine", lambda settings: FakeEngine())
    settings = Settings()
    settings.analysis.enabled = True
    result = pipeline.process_pdf(make_pdf(tmp_path / "paper.pdf"), tmp_path / "out" / "paper", settings)
    assert result.status == "done"
    assert any(issue.code == "ANALYSIS_SKIPPED" for issue in result.document.qa)
    assert not (result.output_dir / "analysis.md").exists()
