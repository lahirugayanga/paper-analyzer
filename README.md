# paper-analyzer

Point it at a folder of research-paper PDFs (physics, quantum, ML: heavy math and vector plots) and it writes, for each
paper:

- the full text as Markdown, with equations inline as LaTeX;
- every display equation as LaTeX **and** a PNG crop, so each transcription can be checked;
- every figure as a 300-dpi PNG, plus a vector PDF crop when the figure is vector;
- figures and tables linked to their captions;
- every page as a clean 200-dpi PNG, linked from the Markdown, as the reference when extracted text looks wrong;
- a QA report that flags anything suspicious instead of silently fixing it.

## Setup

Python 3.11 to 3.13, in any environment:

```bash
conda activate pdftool            # or a venv
uv pip install -e ".[dev,analysis]"   # or: pip install -e ".[dev,analysis]"
mineru-kit models download --tier standard   # about 2 GB; otherwise fetched on first use
```

Optional: `pdflatex` on your PATH enables the LaTeX compile check on equations. Without it, `compiles` stays `null`.

### GPU notes

MinerU 4 runs on ONNX Runtime and llama.cpp through WebGPU/Vulkan, so **PyTorch and CUDA are not required**, and older
NVIDIA, AMD and Intel GPUs work.

| Hardware | What to expect (`standard` tier) |
|---|---|
| GPU with 8 GB or more | Fastest; MinerU's recommended setup |
| 4 GB GPU (tested: GTX 1050 Ti) | Works, measured 3 to 33 s per page; 2 of the 5 test papers ran out of GPU memory and needed the fallback below |
| CPU only (`device: cpu`) | Works, measured about 90 s per page on a 2-page test (6-core laptop CPU) |

If the GPU runs out of memory and `engine.device` is `auto`, the PDF is retried with the small models on the CPU, then
with everything on the CPU. The rest of the batch stays on the route that worked. Each fallback is recorded in
`metadata.json` and the QA report. Setting `device: cuda` turns this off, so a memory error becomes a failed PDF.

## Usage

1. Put your PDFs in the [Papers](Papers) folder. Git ignores its contents, so they are not committed.
2. From the repository root, with your environment active, run:

   ```bash
   paper-analyzer run Papers      # scan once, process everything new, exit
   ```

3. Find the results in `Papers/_analyzed/<pdf_name>/`.

To process new PDFs as you add them, use `paper-analyzer watch Papers`, which processes what is there and then keeps
watching. Either command also takes any other folder, such as `paper-analyzer run "D:/Research/Papers"`.

```text
paper-analyzer run   PAPERS_DIR [--output DIR] [--recursive] [--force] [--debug] [--analyze] [--config FILE]
paper-analyzer watch PAPERS_DIR [--output DIR] [--recursive] [--debug] [--analyze] [--config FILE]
paper-analyzer reprocess PDF_PATH [--output DIR] [--debug] [--analyze] [--config FILE]
paper-analyzer extract-data OUTPUT_PAPER_DIR FIG_ID
```

`python -m paper_analyzer` works too.

- **Output** goes to `PAPERS_DIR/_analyzed/<pdf_name>/` unless you pass `--output`.
- **Scanning** covers the top level only, unless you pass `--recursive`, which mirrors subfolders in the output. The
  output folder, hidden files and partial downloads (`~$*`, `*.part`, `*.crdownload`) are always skipped.
- **Finished PDFs are skipped by SHA-256**, so re-running resumes. `--force` reprocesses them.
- **One bad PDF never stops a batch.** It gets an `error.json`, and the run ends with exit code 1 and a list of failures.
- **Ctrl+C** removes the partial output of the current PDF and exits with code 130. Output appears only when a PDF is
  complete.
- **Watch mode** waits until a new file's size has been stable for `watch.stable_seconds` and processes one PDF at a
  time.
- **`--debug`** renders every page to `pages/` with boxes and ids drawn: the quickest way to check the extraction.
- **`extract-data`** recovers plot data from a vector figure into CSVs and `calibration.json`. It stops with a clear
  message if the plot area is rasterized. Check `calibration.json`: it lists the fit to the axis labels and any warnings.

### Config

CLI flags override `config.yaml`, which overrides built-in defaults. The file comes from `--config`, or else the current
directory. See [config.yaml](config.yaml); unknown keys are an error, so typos cannot go unnoticed.

`engine.backend` is a MinerU tier: `flash`, `basic`, `standard` (default) or `advanced`. See
[docs/mineru-output.md](docs/mineru-output.md) for why, and for everything else verified about MinerU's output.

### Optional analysis

`--analyze` sends each figure and the whole Markdown to the Anthropic API, filling in `description` in `figures.json`
and writing `analysis.md`. It is off by default and **uploads your PDF's content to the API**, unlike the rest of the
tool, which runs locally. It needs `ANTHROPIC_API_KEY`, and without one it is skipped with an `ANALYSIS_SKIPPED` note.
The model comes from `analysis.model`. For models that support it, requests set `fallbacks: "default"`, so a safety
decline is retried by the API on a fallback model.

## Output format

```text
<pdf_name>/
├── <pdf_name>.md        # Markdown; links point at figures/
├── metadata.json        # source, sha256, pages, engine, device, tool versions, timings
├── qa_report.json
├── error.json           # only if processing failed
├── figures/
│   ├── fig_0001.png     # 300 dpi
│   ├── fig_0001.pdf     # vector crop (kind vector or mixed)
│   ├── fig_0001_a.png   # panel crops, when split
│   └── figures.json
├── tables/
│   ├── table_0001.png
│   └── tables.json      # includes the engine's HTML and Markdown
├── equations/
│   ├── eq_0001.png      # display equations only
│   └── equations.json   # inline and display
├── page_images/
│   └── page_000.png     # clean render of each page, 200 dpi; numbered like bbox pages
├── pages/               # only with --debug: lower-resolution renders with boxes drawn on them
└── engine_raw/          # MinerU's untouched output and log
```

Bboxes are in PDF points, origin top-left, as the page is displayed; pages are 0-indexed. Models are in
[models.py](src/paper_analyzer/models.py).

The Markdown has a comment wherever the page changes, such as `<!-- page image: page_images/page_003.png -->`, so a
reader or an LLM agent can open the source page when something looks off. This is how to check an inline equation, which
has no crop. Set `pages.save_images: false` to leave out the images and the comments.

### QA report

Each issue has a `severity`, `code`, `message` and, where it applies, a `ref` (figure, table or equation id) and a
`page_image` (the page to check it against). Page numbers written inside messages start at 1, for people; use
`page_image` in code. It is `null` when an issue has no single page, or when `pages.save_images` is off.

`EQUATION_UNKNOWN_SYMBOL` flags named math text, like `\mathrm{TXG}`, that is not in the page's PDF text. It is skipped on
scanned pages.

### QA codes

| Severity | Codes |
|---|---|
| error | `BBOX_OUT_OF_PAGE`, `BBOX_BAD_PAGE` |
| warning | `EQUATION_UNKNOWN_SYMBOL`, `TEXT_GARBLED`, `CAPTION_MISSING`, `CAPTION_WITHOUT_ITEM`, `CAPTION_LABEL_MISMATCH`, `CAPTION_LINKED_BY_ORDER`, `FIG_NUMBER_GAP`, `FIG_NUMBER_DUPLICATE`, `FIG_NUMBER_ORDER`, `TABLE_NUMBER_GAP`, `TABLE_NUMBER_DUPLICATE`, `TABLE_NUMBER_ORDER`, `EQUATION_DOES_NOT_COMPILE`, `POSSIBLE_MISSED_FIGURE`, `ANALYSIS_FAILED` |
| info | `CAPTION_FROM_REGEX`, `CAPTION_UNNUMBERED`, `CAPTION_NOT_REFERENCED`, `FIGURE_FROM_FALLBACK`, `FIGURE_NOT_PLACED`, `FIGURE_FILTERED`, `FIGURE_KIND_UNKNOWN`, `PANELS_NOT_SPLIT`, `PANEL_ORDER_ASSUMED`, `TEXT_INSIDE_FIGURE`, `ENGINE_NOTE`, `ANALYSIS_SKIPPED` |

## Tests

```bash
pytest                                # fast unit tests
python scripts/fetch_fixtures.py      # real PDFs, see tests/fixtures/SOURCES.md
pytest -m slow                        # full pipeline on every fixture; about 30 minutes on a GTX 1050 Ti
```

## Known limitations

- **A failed equation check does not mean a wrong equation, and a passed one does not mean a right one.** It tests that
  the LaTeX compiles. Compare against the crop when it matters.
- **Inline equations have no crop or exact position**, because MinerU reports no bbox for them. `equations.json` gives
  their `page`; use the page image.
- **`EQUATION_UNKNOWN_SYMBOL` catches only some misreads.** It cannot see a wrong index or a missing superscript, and
  math that a PDF's text layer encodes unusually can raise false alarms.
- **Page comments are placed per paragraph.** A paragraph that crosses a page break is marked with the page it starts
  on, so also check the next page for text near the end of a paragraph.
- **Panels split only when the count matches the caption's `(a)(b)...` letters**, so tightly packed figures stay whole
  (`PANELS_NOT_SPLIT`). Nature-style `a, b` captions are not split. Letters follow the page's own labels where those are
  text, otherwise reading order (`PANEL_ORDER_ASSUMED`).
- **Vector PDF crops are clipped, not rewritten.** The file still contains the whole source page's content, so it can be
  larger than the figure suggests. Do not share one assuming the rest of the page is gone.
- **Whole-engine failures are not rescued.** A crash gives `error.json`. The figure fallback, which works from the PDF's
  own drawings and images, covers pages where the engine missed a figure or returned unusable boxes, but not a run with no engine output at all.
- **Captions on another page** are linked only for a dedicated caption list with an exact count match, and that is
  always flagged (`CAPTION_LINKED_BY_ORDER`).
- **`extract-data` reads plots drawn in standard ways.** Unusual tick formats, or many panels sharing labels, can
  calibrate wrongly or not at all. Series can include non-data paths such as legend frames. Labels drawn entirely as
  paths have no text to read. Always check `calibration.json`.
- **The `marker` engine is a stub.** Do not install Marker in the same environment as MinerU.

## Licensing

- **MinerU 4 is Apache-2.0 with additional terms** ("MinerU Open Source License"), no longer AGPL as in earlier versions:
  a separate license is needed above 100 million monthly users or USD 20 million monthly revenue, and online services
  must credit MinerU. Check the current terms in its package, as they have changed between versions.
- **PDF access uses permissive licenses.** pypdfium2 (Apache-2.0 or BSD-3-Clause; PDFium is BSD-3-Clause) renders pages
  and writes vector crops. pdfplumber and pdfminer.six (MIT) read text, vector paths and image positions. All of it is in
  [pdf.py](src/paper_analyzer/pdf.py).
- **PyMuPDF (AGPL-3.0) is only a test dependency**, in the `dev` extra: the tests use it to draw their sample PDFs. The
  tool does not need it to run.

This project's `pyproject.toml` declares AGPL-3.0, chosen when the tool depended on PyMuPDF.
