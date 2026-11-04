import json
from pathlib import Path

from paper_analyzer.scanner import default_output_root, find_pdfs, plan_scan
from paper_analyzer.utils.hashing import sha256_file


def touch(path: Path, content: bytes = b"%PDF-1.4") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def names(paths: list[Path]) -> list[str]:
    return [path.name for path in paths]


def test_matches_pdf_case_insensitively(tmp_path):
    touch(tmp_path / "a.pdf")
    touch(tmp_path / "b.PDF")
    touch(tmp_path / "c.PdF")
    touch(tmp_path / "notes.txt")
    assert names(find_pdfs(tmp_path, default_output_root(tmp_path))) == ["a.pdf", "b.PDF", "c.PdF"]


def test_skips_hidden_and_partial_files(tmp_path):
    touch(tmp_path / "good.pdf")
    touch(tmp_path / ".hidden.pdf")
    touch(tmp_path / "~$lock.pdf")
    touch(tmp_path / "x.pdf.part")
    touch(tmp_path / "y.pdf.crdownload")
    touch(tmp_path / "z.part")
    assert names(find_pdfs(tmp_path, default_output_root(tmp_path))) == ["good.pdf"]


def test_recursive_off_and_on(tmp_path):
    touch(tmp_path / "top.pdf")
    touch(tmp_path / "sub" / "deep" / "nested.pdf")
    root = default_output_root(tmp_path)
    assert names(find_pdfs(tmp_path, root)) == ["top.pdf"]
    assert sorted(names(find_pdfs(tmp_path, root, recursive=True))) == ["nested.pdf", "top.pdf"]


def test_never_enters_output_or_hidden_folders(tmp_path):
    touch(tmp_path / "top.pdf")
    touch(tmp_path / "_analyzed" / "top" / "figures" / "fig_0001.pdf")
    touch(tmp_path / ".cache" / "secret.pdf")
    assert names(find_pdfs(tmp_path, default_output_root(tmp_path), recursive=True)) == ["top.pdf"]


def test_custom_output_inside_papers_dir_is_skipped(tmp_path):
    touch(tmp_path / "top.pdf")
    touch(tmp_path / "results" / "top" / "fig.pdf")
    assert names(find_pdfs(tmp_path, tmp_path / "results", recursive=True)) == ["top.pdf"]


def test_path_with_spaces(tmp_path):
    papers = tmp_path / "My Research Papers"
    pdf = touch(papers / "A  Quantum   Paper.pdf")
    plan = plan_scan(papers, default_output_root(papers))
    assert plan.jobs[0].pdf == pdf
    assert plan.jobs[0].output_dir == papers / "_analyzed" / "A Quantum Paper"


def test_recursive_mirrors_subfolders(tmp_path):
    touch(tmp_path / "x" / "same.pdf", b"one")
    touch(tmp_path / "y" / "same.pdf", b"two")
    plan = plan_scan(tmp_path, default_output_root(tmp_path), recursive=True)
    assert [job.output_dir for job in plan.jobs] == [
        tmp_path / "_analyzed" / "x" / "same",
        tmp_path / "_analyzed" / "y" / "same",
    ]


def test_name_collision_gets_hash_suffix(tmp_path):
    touch(tmp_path / "a  b.pdf", b"one")
    touch(tmp_path / "a b.pdf", b"two")
    outputs = [job.output_dir.name for job in plan_scan(tmp_path, default_output_root(tmp_path)).jobs]
    assert outputs[0] == "a b"
    assert outputs[1].startswith("a b_")


def test_new_vs_done_by_hash(tmp_path):
    pdf = touch(tmp_path / "paper.pdf", b"one")
    touch(tmp_path / "other.pdf", b"two")
    out = tmp_path / "_analyzed" / "paper"
    out.mkdir(parents=True)
    (out / "metadata.json").write_text(json.dumps({"source": str(pdf), "sha256": sha256_file(pdf)}))

    plan = plan_scan(tmp_path, default_output_root(tmp_path))
    assert names([job.pdf for job in plan.done]) == ["paper.pdf"]
    assert names([job.pdf for job in plan.new]) == ["other.pdf"]

    pdf.write_bytes(b"changed")
    assert len(plan_scan(tmp_path, default_output_root(tmp_path)).new) == 2


def test_output_folder_owned_by_another_pdf_gets_suffix(tmp_path):
    touch(tmp_path / "a b.pdf", b"one")
    out = tmp_path / "_analyzed" / "a b"
    out.mkdir(parents=True)
    (out / "metadata.json").write_text(json.dumps({"source": "/elsewhere/a  b.pdf", "sha256": "x"}))
    job = plan_scan(tmp_path, default_output_root(tmp_path)).jobs[0]
    assert job.output_dir.name.startswith("a b_")
