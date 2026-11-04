import queue
import threading
import time
from pathlib import Path

from watchdog.events import FileCreatedEvent, FileMovedEvent
from watchdog.observers import Observer

from paper_analyzer.config import Settings, WatchConfig
from paper_analyzer.pipeline import ProcessResult
from paper_analyzer.watcher import PdfEventHandler, drain_queue, wait_until_stable


def handler_for(tmp_path, recursive=False):
    jobs = queue.Queue()
    return PdfEventHandler(tmp_path, tmp_path / "_analyzed", recursive, jobs), jobs


def queued(jobs):
    return [jobs.get_nowait() for _ in range(jobs.qsize())]


def test_new_pdf_is_queued(tmp_path):
    handler, jobs = handler_for(tmp_path)
    handler.on_created(FileCreatedEvent(str(tmp_path / "paper.PDF")))
    assert queued(jobs) == [tmp_path / "paper.PDF"]


def test_output_folder_and_junk_are_ignored(tmp_path):
    handler, jobs = handler_for(tmp_path, recursive=True)
    for path in (
        tmp_path / "_analyzed" / "x" / "figures" / "fig_0001.pdf",
        tmp_path / ".hidden.pdf",
        tmp_path / ".cache" / "x.pdf",
        tmp_path / "~$lock.pdf",
        tmp_path / "x.pdf.part",
        tmp_path / "notes.txt",
    ):
        handler.on_created(FileCreatedEvent(str(path)))
    assert queued(jobs) == []


def test_custom_output_folder_is_ignored(tmp_path):
    jobs = queue.Queue()
    handler = PdfEventHandler(tmp_path, tmp_path / "results", True, jobs)
    handler.on_created(FileCreatedEvent(str(tmp_path / "results" / "a" / "fig.pdf")))
    assert queued(jobs) == []


def test_subfolders_need_recursive(tmp_path):
    handler, jobs = handler_for(tmp_path, recursive=False)
    handler.on_created(FileCreatedEvent(str(tmp_path / "sub" / "x.pdf")))
    assert queued(jobs) == []

    handler, jobs = handler_for(tmp_path, recursive=True)
    handler.on_created(FileCreatedEvent(str(tmp_path / "sub" / "x.pdf")))
    assert queued(jobs) == [tmp_path / "sub" / "x.pdf"]


def test_rename_from_a_partial_download_is_queued(tmp_path):
    handler, jobs = handler_for(tmp_path)
    handler.on_moved(FileMovedEvent(str(tmp_path / "x.crdownload"), str(tmp_path / "x.pdf")))
    assert queued(jobs) == [tmp_path / "x.pdf"]


def test_stable_wait_returns_after_size_settles(tmp_path):
    path = tmp_path / "growing.pdf"
    path.write_bytes(b"x")

    def grow():
        for _ in range(3):
            time.sleep(0.05)
            with path.open("ab") as handle:
                handle.write(b"y")

    writer = threading.Thread(target=grow)
    writer.start()
    started = time.monotonic()
    assert wait_until_stable(path, 0.2, poll_seconds=0.02)
    writer.join()
    assert path.stat().st_size == 4
    assert time.monotonic() - started >= 0.3  # 3 writes at 50ms, then 200ms of quiet


def test_stable_wait_gives_up_when_the_file_vanishes(tmp_path):
    assert not wait_until_stable(tmp_path / "gone.pdf", 0.1, poll_seconds=0.01)


def test_stable_wait_gives_up_on_a_file_that_stays_empty(tmp_path):
    path = tmp_path / "empty.pdf"
    path.touch()
    assert not wait_until_stable(path, 0.01, poll_seconds=0.01, empty_timeout=0.05)


def test_jobs_run_one_at_a_time(tmp_path):
    papers = tmp_path
    (papers / "a.pdf").write_bytes(b"a")
    (papers / "b.pdf").write_bytes(b"b")
    jobs = queue.Queue()
    jobs.put(papers / "a.pdf")
    jobs.put(papers / "gone.pdf")
    jobs.put(papers / "b.pdf")

    active = 0
    seen = []

    def process(pdf: Path, output_dir: Path, settings: Settings) -> ProcessResult:
        nonlocal active
        active += 1
        assert active == 1
        seen.append((pdf.name, output_dir.name))
        active -= 1
        return ProcessResult(pdf, output_dir, "done")

    settings = Settings(watch=WatchConfig(stable_seconds=0))
    drain_queue(jobs, papers, papers / "_analyzed", settings, process=process)
    assert seen == [("a.pdf", "a"), ("b.pdf", "b")]


def test_end_to_end_with_a_real_observer(tmp_path):
    handler, jobs = handler_for(tmp_path)
    observer = Observer()
    observer.schedule(handler, str(tmp_path), recursive=False)
    observer.start()
    try:
        (tmp_path / "arrives.pdf").write_bytes(b"%PDF")
        deadline = time.monotonic() + 5
        while jobs.empty() and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        observer.stop()
        observer.join()
    assert tmp_path / "arrives.pdf" in queued(jobs)
