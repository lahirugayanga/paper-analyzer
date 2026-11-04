"""Command line: run | watch | reprocess | extract-data."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from loguru import logger

from paper_analyzer.config import ConfigError, Settings, load_settings
from paper_analyzer.pipeline import ProcessResult, process_pdf
from paper_analyzer.scanner import default_output_root, output_dir_for_pdf, plan_scan

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

EXIT_INTERRUPTED = 130

_PapersDir = typer.Argument(..., help="Folder containing the PDFs.", show_default=False)
_Output = typer.Option(None, "--output", help="Output folder. Default: <PAPERS_DIR>/_analyzed.")
_Recursive = typer.Option(None, "--recursive/--no-recursive", help="Include subfolders.")
_Debug = typer.Option(None, "--debug/--no-debug", help="Render page overlays into pages/.")
_Analyze = typer.Option(None, "--analyze/--no-analyze", help="Run the LLM analysis step.")
_Config = typer.Option(None, "--config", help="Config file. Default: ./config.yaml if present.")


def _configure_logging(level: str) -> None:
    """Quiet for batch runs, where the progress lines are the output. No variable dumps in tracebacks."""
    logger.remove()
    logger.add(sys.stderr, level=level, backtrace=False, diagnose=False)


def _fail(message: str) -> typer.Exit:
    typer.secho(f"Error: {message}", fg=typer.colors.RED, err=True)
    return typer.Exit(2)


def _resolve_papers_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.exists():
        raise _fail(f"papers folder does not exist: {resolved}")
    if not resolved.is_dir():
        raise _fail(f"papers folder is not a directory: {resolved}")
    typer.echo(f"Papers folder: {resolved}")
    return resolved


def _settings(config: Path | None, **overrides) -> Settings:
    try:
        return load_settings(config, **overrides)
    except ConfigError as exc:
        raise _fail(str(exc)) from exc


def _output_root(settings: Settings, papers_dir: Path) -> Path:
    if settings.output_dir is None:
        return default_output_root(papers_dir)
    return Path(settings.output_dir).expanduser().resolve()


def _print_summary(results: list[ProcessResult]) -> None:
    if not results:
        return
    headers = ("PDF", "figures", "tables", "equations", "QA warn", "QA err", "time")
    rows = []
    for result in results:
        name = result.pdf.name
        if result.document is None:
            rows.append((name, "-", "-", "-", "-", "-", f"{result.status} ({result.seconds:.0f}s)"))
            continue
        doc = result.document
        rows.append(
            (
                name,
                str(len(doc.figures)),
                str(len(doc.tables)),
                str(len(doc.equations)),
                str(sum(issue.severity == "warning" for issue in doc.qa)),
                str(sum(issue.severity == "error" for issue in doc.qa)),
                f"{result.seconds:.0f}s",
            )
        )
    widths = [max(len(row[i]) for row in (headers, *rows)) for i in range(len(headers))]
    typer.echo("")
    for row in (headers, *rows):
        typer.echo("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip())


def _finish(results: list[ProcessResult]) -> None:
    """Print the summary table and failures, and exit 1 if anything failed."""
    _print_summary(results)
    failed = [result for result in results if result.status == "failed"]
    if failed:
        typer.secho(f"\n{len(failed)} PDF(s) failed:", fg=typer.colors.RED)
        for result in failed:
            typer.echo(f"  {result.pdf}  ->  {result.error_path}")
        raise typer.Exit(1)


def _process_one(index: int, total: int, pdf: Path, output_dir: Path, settings: Settings, force: bool) -> ProcessResult:
    typer.echo(f"[{index}/{total}] {pdf.name} ... ", nl=False)
    result = process_pdf(pdf, output_dir, settings, force=force)
    if result.status == "failed":
        typer.secho(f"FAILED ({result.seconds:.0f}s)", fg=typer.colors.RED)
    else:
        typer.echo(f"{result.status} ({result.seconds:.0f}s)")
    return result


@app.command()
def run(
    papers_dir: Path = _PapersDir,
    output: Optional[Path] = _Output,
    recursive: Optional[bool] = _Recursive,
    force: bool = typer.Option(False, "--force", help="Reprocess PDFs that are already done."),
    debug: Optional[bool] = _Debug,
    analyze: Optional[bool] = _Analyze,
    config: Optional[Path] = _Config,
) -> None:
    """Scan PAPERS_DIR once, process every new PDF, then exit."""
    _configure_logging("ERROR")
    settings = _settings(config, output_dir=output, recursive=recursive, debug=debug, analyze=analyze)
    papers = _resolve_papers_dir(papers_dir)
    plan = plan_scan(papers, _output_root(settings, papers), settings.recursive)
    action = "reprocessing" if force else "skipping"
    typer.echo(f"Found {len(plan.jobs)} PDFs ({len(plan.new)} new, {len(plan.done)} already processed, {action})")

    jobs = plan.jobs if force else plan.new
    results: list[ProcessResult] = []
    try:
        for index, job in enumerate(jobs, 1):
            results.append(_process_one(index, len(jobs), job.pdf, job.output_dir, settings, force))
    except KeyboardInterrupt:
        typer.secho("\nInterrupted. Partial output removed; re-run to resume.", fg=typer.colors.YELLOW)
        _print_summary(results)
        raise typer.Exit(EXIT_INTERRUPTED) from None
    _finish(results)


@app.command()
def watch(
    papers_dir: Path = _PapersDir,
    output: Optional[Path] = _Output,
    recursive: Optional[bool] = _Recursive,
    debug: Optional[bool] = _Debug,
    analyze: Optional[bool] = _Analyze,
    config: Optional[Path] = _Config,
) -> None:
    """Process existing PDFs in PAPERS_DIR, then keep watching for new ones."""
    from paper_analyzer.watcher import watch_folder

    _configure_logging("INFO")
    settings = _settings(config, output_dir=output, recursive=recursive, debug=debug, analyze=analyze)
    papers = _resolve_papers_dir(papers_dir)
    watch_folder(papers, _output_root(settings, papers), settings)


@app.command()
def reprocess(
    pdf_path: Path = typer.Argument(..., help="The PDF to process again.", show_default=False),
    output: Optional[Path] = _Output,
    debug: Optional[bool] = _Debug,
    analyze: Optional[bool] = _Analyze,
    config: Optional[Path] = _Config,
) -> None:
    """Process one PDF again, replacing its previous output."""
    _configure_logging("ERROR")
    settings = _settings(config, output_dir=output, debug=debug, analyze=analyze)
    pdf = pdf_path.expanduser().resolve()
    if not pdf.is_file():
        raise _fail(f"PDF not found: {pdf}")
    root = None if settings.output_dir is None else _output_root(settings, pdf.parent)
    try:
        result = _process_one(1, 1, pdf, output_dir_for_pdf(pdf, root), settings, force=True)
    except KeyboardInterrupt:
        typer.secho("\nInterrupted. Partial output removed.", fg=typer.colors.YELLOW)
        raise typer.Exit(EXIT_INTERRUPTED) from None
    _finish([result])


@app.command("extract-data")
def extract_data(
    output_paper_dir: Path = typer.Argument(..., help="A paper's output folder.", show_default=False),
    fig_id: str = typer.Argument(..., help="Figure id, e.g. fig_0001.", show_default=False),
) -> None:
    """Recover plot data from a vector figure into CSV files."""
    from paper_analyzer.extract.figures.plot_data import PlotDataError, extract_plot_data

    paper_dir = output_paper_dir.expanduser().resolve()
    if not (paper_dir / "figures" / "figures.json").is_file():
        raise _fail(f"not a paper output folder (no figures/figures.json): {paper_dir}")
    try:
        out_dir = extract_plot_data(paper_dir, fig_id)
    except PlotDataError as exc:
        raise _fail(str(exc)) from exc
    typer.echo(f"Wrote {out_dir}")
