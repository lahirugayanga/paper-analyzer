# MinerU output, as verified

Verified against **MinerU 4.1.7** on real fixtures. MinerU's format has changed a lot between versions, so re-check
this page before upgrading past 4.x. `engines/mineru.py` refuses middle JSON with a schema version other than `2.x`.

## How it is installed and run

- Install with `mineru>=4,<5`. The `mineru[core]` extra from older docs no longer exists.
- The default install uses ONNX Runtime and llama.cpp. **It does not need PyTorch.**
- We run `mineru-kit parse <pdf> -o <out>.zip -f zip --tier <tier>`:
  - `mineru-kit` is stateless. `mineru parse` instead needs a background server and a document library, parses only
    the first 10 pages by default, and has telemetry on by default.
  - MinerU's docs state that `mineru-kit parse` is outside the telemetry's scope.
  - `--remote` would upload the PDF to mineru.net. We never pass it, so parsing is local.
- Models are downloaded on first use to `~/.mineru/models`, or ahead of time with
  `mineru-kit models download --tier standard` (about 2 GB).
- MinerU may write its detected device to `~/.mineru/config.yaml`. Our environment variables take precedence over it.

## Tiers replace `pipeline` / VLM

`engine.backend` takes a MinerU tier: `flash`, `basic`, `standard` or `advanced`.

We default to `standard`. On the heavy-math fixture (15 pages, GTX 1050 Ti) `standard` took 404 s and `basic` 305 s.
Layout detection found the same blocks on both, but `standard` gave cleaner LaTeX:

| Measure on the heavy-math fixture | `basic` | `standard` |
|---|---|---|
| "log N" is transcribed as | `\operatorname { l o g } ( N )` | `\log (N)` |
| Uses of `\operatorname` in the Markdown | 71 | 5 |
| Display equations | 71 | 71 |
| `\otimes` / `\dagger` found | 12 / 13 | 12 / 13 |

## Device selection

| `engine.device` | `MINERU_MODEL_ONNX_DEVICE` | `MINERU_LLAMA_CPP_BACKEND` |
|---|---|---|
| `auto` | `auto` | `auto` (follows the ONNX decision) |
| `cuda`, `mps` | `gpu` | `vulkan` |
| `cpu` | `cpu` | `cpu` |

GPU inference goes through WebGPU/Vulkan, not CUDA, so it also works on an old card such as a GTX 1050 Ti. Despite the
config value's name, `cuda` means "use the GPU".

**On small GPUs the `standard` tier can run out of memory**, because the VLM and the small models share the card. The
log shows `VK_ERROR_OUT_OF_DEVICE_MEMORY` and MinerU exits with code 1. With `device: auto` we retry with the small
models on CPU, then with everything on CPU. The rest of the batch stays on the route that worked. Each fallback is
recorded in `metadata.json` (`device`) and in the QA report (`ENGINE_NOTE`).

## Output files (inside the zip)

| File | Use |
|---|---|
| `markdown.md` | The engine's Markdown, our starting point |
| `middle_json.json` | Primary source: blocks, bboxes, inline equations, table HTML |
| `structured_content.json` | The same blocks in the same order, used for table Markdown |
| `images/` | The engine's own crops. We render ours from the PDF, at 300 dpi |

## Bounding boxes

- **Normalized page fractions, 0 to 1, origin top-left**: `[x0, y0, x1, y1]`, rounded to 3 decimals (about 0.6 pt).
- Page sizes in points are in `extensions.docvortex_layout.pages[].{page_idx, width_pt, height_pt}`. They matched
  PyMuPDF's `page.rect` on every fixture.
- To convert: multiply by the page size (`utils/coords.py`). Checked by eye with overlays on every fixture.
- **Rotated pages**: sizes and boxes refer to the page as displayed, like `page.rect`. PyMuPDF's `get_text`,
  `get_drawings`, `cluster_drawings`, `get_image_info` and `show_pdf_page(clip=)` use unrotated coordinates instead.
  `utils/coords.py` converts between them.

## `middle_json.json`

```json
{"schema": "docvortex.middle", "schema_version": "2.0", "is_full_document": true,
 "extensions": {"mineru": {"tier": "standard", "parse_mode": "txt"}, "docvortex_layout": {"pages": []}},
 "pages": [{"page_idx": 0, "blocks": []}]}
```

| Block `type` | RawBlock type | Fields used |
|---|---|---|
| `image`, `chart` | `figure` | `content[]` with `*_body` (`bbox`, `image_path`) and `*_caption` (`bbox`, `content`) |
| `table` | `table` | `content[]` with `table_caption` and `table_body` (`bbox`, `image_path`, `content` is HTML) |
| `equation` | `equation` | `content` is a LaTeX string, may include `\tag{n}`; `image_path` |
| `text` | `text` | `content[]` of inline spans |
| `doc_title`, `paragraph_title` | `title` | `content[]`, `level` |
| `ref_text` | `reference` | `content[]` |
| `header`, `footer`, `page_number`, `aside_text`, ... | `furniture` | none |

Inline span types: `text` (`content`, optional `styles`), `equation_inline` (`content` is LaTeX), `hyperlink` (`url`,
`content[]`).

Other fields: `index` is a reading-order position, and `continues_prev` marks a paragraph that carries over from the
previous column or page.

## Quirks that matter downstream

- **Multi-panel figures are split across sibling blocks.** FIG. 2 of the multi-panel fixture arrives as two `image`
  blocks. Bare panel labels such as `(c)` are attached as `image_caption`s, and the real caption sits on only one
  block. `extract/figures/locate.py` merges them. Without this, panels become uncaptioned "figures".
- **Captions may sit above the body**, so `content[]` order varies: test each part's `type`.
- **Table captions use Roman numerals** in APS-style papers (`TABLE I`), which is why the caption regex accepts them.
- **The Markdown does not link equation crops.** Display equations are `$$` blocks with `\tag{n}` kept inside.
- **Tables in the Markdown are pipe tables** from `structured_content.json`. The HTML is only in the JSON.
- **Scans with a hidden OCR layer** have a text layer, so "no text" alone does not detect them. `locate.is_scanned_page`
  also checks for one image covering the page.
