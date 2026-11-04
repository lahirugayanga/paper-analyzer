"""Watch mode: process what is there, then each new PDF once its size has stopped changing."""

from __future__ import annotations

import queue
import time
from collections.abc import Callable
from pathlib import Path

from loguru import logger
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from paper_analyzer.config import Settings
from paper_analyzer.pipeline import ProcessResult, process_pdf
from paper_analyzer.scanner import DEFAULT_OUTPUT_NAME, assign_output_dir, is_candidate, is_inside, plan_scan

_POLL_SECONDS = 0.5
_QUEUE_POLL_SECONDS = 1.0
_EMPTY_FILE_TIMEOUT_SECONDS = 60.0


def wait_until_stable(
    path: Path,
    stable_seconds: float,
    poll_seconds: float = _POLL_SECONDS,
    empty_timeout: float = _EMPTY_FILE_TIMEOUT_SECONDS,
) -> bool:
    """Block until path's size has held steady for stable_seconds.

    False if the file disappears, or stays empty for empty_timeout: a copy that never started must
    not block the queue.
    """
    last_size = -1
    steady_since = time.monotonic()
    while True:
        try:
            size = path.stat().st_size
        except OSError:
            return False
        now = time.monotonic()
        if size != last_size:
            last_size = size
            steady_since = now
        elif size == 0 and now - steady_since >= empty_timeout:
            return False
        elif size > 0 and now - steady_since >= stable_seconds:
            return True
        time.sleep(poll_seconds)


class PdfEventHandler(FileSystemEventHandler):
    """Queues new PDFs inside papers_dir. Everything in the output folder is ignored."""

    def __init__(self, papers_dir: Path, output_root: Path, recursive: bool, jobs: "queue.Queue[Path]") -> None:
        self.papers_dir = papers_dir
        self.output_root = output_root
        self.recursive = recursive
        self.jobs = jobs

    def _accept(self, path: Path) -> bool:
        if is_inside(path, self.output_root) or not is_candidate(path) or not is_inside(path, self.papers_dir):
            return False
        relative = path.relative_to(self.papers_dir)
        if not self.recursive and len(relative.parts) > 1:
            return False
        return not any(part.startswith(".") or part == DEFAULT_OUTPUT_NAME for part in relative.parts[:-1])

    def _handle(self, raw_path: str | bytes) -> None:
        path = Path(raw_path.decode() if isinstance(raw_path, bytes) else raw_path)
        if self._accept(path):
            self.jobs.put(path)

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._handle(event.src_path)

    def on_moved(self, event: FileSystemEvent) -> None:
        # Browsers download to a temporary name and rename to .pdf when finished.
        if not event.is_directory:
            self._handle(event.dest_path)


def drain_queue(
    jobs: "queue.Queue[Path]",
    papers_dir: Path,
    output_root: Path,
    settings: Settings,
    process: Callable[[Path, Path, Settings], ProcessResult] = process_pdf,
    report: Callable[[ProcessResult], None] = lambda result: None,
) -> None:
    """Process everything queued, one at a time (GPU memory)."""
    while True:
        try:
            pdf = jobs.get_nowait()
        except queue.Empty:
            return
        if not wait_until_stable(pdf, settings.watch.stable_seconds):
            logger.warning("{} disappeared or stayed empty; not processing it", pdf)
            continue
        report(process(pdf, assign_output_dir(pdf, papers_dir, output_root, set()), settings))


def _report(result: ProcessResult) -> None:
    if result.status == "failed":
        logger.error("{} failed: see {}", result.pdf.name, result.error_path)
    else:
        logger.info("{} {} ({:.0f}s)", result.pdf.name, result.status, result.seconds)


def watch_folder(papers_dir: Path, output_root: Path, settings: Settings) -> None:
    """Runs until Ctrl+C."""
    jobs: queue.Queue[Path] = queue.Queue()
    for job in plan_scan(papers_dir, output_root, settings.recursive).new:
        jobs.put(job.pdf)

    observer = Observer()
    handler = PdfEventHandler(papers_dir, output_root, settings.recursive, jobs)
    observer.schedule(handler, str(papers_dir), recursive=settings.recursive)
    observer.start()
    logger.info("Watching {} (Ctrl+C to stop)", papers_dir)
    try:
        while True:
            drain_queue(jobs, papers_dir, output_root, settings, report=_report)
            time.sleep(_QUEUE_POLL_SECONDS)
    except KeyboardInterrupt:
        logger.info("Stopping. Partial output removed; finished PDFs are kept.")
    finally:
        observer.stop()
        observer.join()
