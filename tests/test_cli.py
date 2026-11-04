import json

import pytest
from typer.testing import CliRunner

from paper_analyzer import cli
from paper_analyzer.pipeline import ProcessResult
from paper_analyzer.utils.hashing import sha256_file

runner = CliRunner()


@pytest.fixture(autouse=True)
def no_config_in_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def fake_process(pdf, output_dir, settings, force=False):
        seen.append((pdf, output_dir, force))
        status = "failed" if pdf.stem == "bad" else "done"
        error = output_dir / "error.json" if status == "failed" else None
        return ProcessResult(pdf, output_dir, status, seconds=1.0, error_path=error)

    monkeypatch.setattr(cli, "process_pdf", fake_process)
    return seen


def test_missing_folder_is_a_clear_error(tmp_path, calls):
    result = runner.invoke(cli.app, ["run", str(tmp_path / "nope")])
    assert result.exit_code == 2
    assert "does not exist" in result.output


def test_file_instead_of_folder_is_a_clear_error(tmp_path, calls):
    target = tmp_path / "a.pdf"
    target.write_bytes(b"x")
    result = runner.invoke(cli.app, ["run", str(target)])
    assert result.exit_code == 2
    assert "not a directory" in result.output


def test_run_prints_plan_and_writes_under_analyzed(tmp_path, calls):
    papers = tmp_path / "My Papers"
    papers.mkdir()
    (papers / "good.pdf").write_bytes(b"x")
    result = runner.invoke(cli.app, ["run", str(papers)])
    assert result.exit_code == 0, result.output
    assert "Found 1 PDFs (1 new, 0 already processed, skipping)" in result.output
    assert "[1/1] good.pdf" in result.output
    assert calls[0][1] == papers / "_analyzed" / "good"


def test_exit_code_one_lists_failures(tmp_path, calls):
    (tmp_path / "bad.pdf").write_bytes(b"x")
    (tmp_path / "good.pdf").write_bytes(b"y")
    result = runner.invoke(cli.app, ["run", str(tmp_path)])
    assert result.exit_code == 1
    assert "1 PDF(s) failed" in result.output
    assert "error.json" in result.output
    assert len(calls) == 2  # the failure did not stop the batch


def test_output_flag_overrides_default(tmp_path, calls):
    papers = tmp_path / "papers"
    papers.mkdir()
    (papers / "good.pdf").write_bytes(b"x")
    result = runner.invoke(cli.app, ["run", str(papers), "--output", str(tmp_path / "elsewhere")])
    assert result.exit_code == 0, result.output
    assert calls[0][1] == tmp_path / "elsewhere" / "good"


def test_keyboard_interrupt_exits_130(tmp_path, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "process_pdf", interrupted)
    (tmp_path / "a.pdf").write_bytes(b"x")
    result = runner.invoke(cli.app, ["run", str(tmp_path)])
    assert result.exit_code == cli.EXIT_INTERRUPTED
    assert "re-run to resume" in result.output


def test_force_says_reprocessing_and_runs_finished_pdfs(tmp_path, calls):
    pdf = tmp_path / "good.pdf"
    pdf.write_bytes(b"x")
    out = tmp_path / "_analyzed" / "good"
    out.mkdir(parents=True)
    (out / "metadata.json").write_text(json.dumps({"source": str(pdf), "sha256": sha256_file(pdf)}))

    result = runner.invoke(cli.app, ["run", str(tmp_path)])
    assert "(0 new, 1 already processed, skipping)" in result.output
    assert calls == []

    result = runner.invoke(cli.app, ["run", str(tmp_path), "--force"])
    assert "(0 new, 1 already processed, reprocessing)" in result.output
    assert len(calls) == 1
    assert calls[0][2] is True


def test_reprocess_forces(tmp_path, calls):
    pdf = tmp_path / "good.pdf"
    pdf.write_bytes(b"x")
    result = runner.invoke(cli.app, ["reprocess", str(pdf)])
    assert result.exit_code == 0, result.output
    assert calls == [(pdf, tmp_path / "_analyzed" / "good", True)]
