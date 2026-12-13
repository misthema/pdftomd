# pdftomd

Convert PDF, EPUB and MOBI documents into Markdown — locally, with a language model doing the part that plain text extraction cannot.

No cloud account, no API key required. Point it at a model server running on your own machine (LM Studio, Ollama, llama.cpp, vLLM) and it uses that model to describe the images and figures inside your documents.

```
report.pdf  ──►  report.md  +  report_assets/report_p12_img1.png
                                "A bar chart showing revenue rising
                                 from 2019 to 2023."
```

## Why bother

Plain PDF text extraction gives you the words and throws away the pictures. For a technical manual, a paper, a textbook or a report, the diagrams are half the content. This tool keeps them and writes a short description under each one, so the Markdown stands on its own — and so a search engine or an LLM can find the figure by what it shows.

It also handles the awkward documents:

| Problem | What happens |
|---|---|
| CMYK images from print-ready PDFs | Converted to RGB automatically |
| Grayscale, spot-colour, ICC-profiled images | Converted and saved as PNG |
| Alpha-mask and stencil images | Pillow fallback saves them anyway |
| Icons, rules and borders | Skipped, so you do not pay for a model call on them |
| Scanned pages with no text at all | Routed to `transcribe`, which reads the page as an image |
| EPUB and MOBI | Images and chapters pulled out, MOBI via Calibre |
| Any subject at all | Nothing is tuned for a particular field |

## Install

```bash
git clone https://github.com/misthema/pdftomd.git pdftomd
cd pdftomd
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install .
```

Add EPUB and MOBI support:

```bash
pip install ".[epub]"
```

MOBI also needs Calibre's `ebook-convert` on your `PATH`. The command tells you if it is missing.

Python 3.9 or newer. The only core dependencies are PyMuPDF, requests and Pillow — no PyTorch, no CUDA.

## Quick start

```bash
# Convert one file. No model running? Add --no-llm and you still get the text.
pdftomd convert report.pdf

# Text and images only, no model needed
pdftomd convert report.pdf --no-llm

# A whole folder, skipping anything already converted
pdftomd batch convert ~/Documents/books
```

Output lands beside the input: `report.md` and `report_assets/`.

## The model server (optional, but this is the good part)

Anything that speaks the OpenAI chat API will do. The default is LM Studio on `localhost:1234`.

1. Start your server and load a **vision-capable** model — one that can look at an image and describe it. `Qwen2-VL`, `InternVL`, `Llama-3.2-Vision`, `MiniCPM-V` and similar all work.
2. Run `pdftomd convert`. It asks the server which model is loaded and uses it.

Point it elsewhere with a flag or an environment variable:

```bash
pdftomd convert report.pdf --api-base http://192.168.1.50:8080
pdftomd convert report.pdf --api-base http://127.0.0.1:11434    # Ollama
pdftomd convert report.pdf --model qwen2-vl-7b-instruct        # name it yourself
```

| Variable | Meaning | Default |
|---|---|---|
| `PDFTOMD_API_BASE` | server URL | `http://127.0.0.1:1234` |
| `PDFTOMD_API_KEY` | API key, if the server wants one | `not-needed` |
| `PDFTOMD_MODEL` | model name | ask the server |

Both `http://host:1234` and `http://host:1234/v1` are accepted.

If no server answers, the command says so and converts anyway — you lose the image descriptions, nothing else. It does not fail.

## Commands

`pdftomd <command> --help` lists the options for any of them.

### `convert` — documents to Markdown

```bash
pdftomd convert book.pdf
pdftomd convert book.epub --no-llm
pdftomd convert big.pdf -o out/notes/ --workers 8
pdftomd convert book.pdf --assets-dir ./figures
```

| Option | Meaning |
|---|---|
| `-o, --output-dir DIR` | Where the `.md` goes (default: beside the input) |
| `--assets-dir DIR` | Where images go (default: `<output-dir>/<name>_assets`) |
| `--no-llm` | Extract text and images only, no model calls |
| `--workers N` | Parallel model requests (default 4) |
| `--min-image-dim N` | Skip images under this size in pixels (default 50) |
| `--min-image-bytes N` | Skip images smaller than this on disk (default 1024) |
| `--max-aspect N` | Skip images whose sides differ by more than N (default 4) |
| `--api-base`, `--api-key`, `--model` | Which server and model to use |

The image filters matter: clean line drawings compress to a couple of kilobytes, so size on disk is a poor signal and dimension is the better one. Raise `--min-image-dim` on a document full of decorative clip art.

### `transcribe` — for scans

```bash
pdftomd transcribe scanned.pdf
pdftomd transcribe scanned.pdf --start 10 --end 40 --dpi 200
pdftomd transcribe scanned.pdf --dry-run
```

Renders each page to an image and asks a vision model to transcribe it. This is the fallback for documents where `convert` returns nothing but page furniture. It is slow by design — one model call per page — so run `convert` first and reach for this only when the Markdown comes out empty.

| Option | Meaning |
|---|---|
| `--start N` / `--end N` | Page range, counting from 1 |
| `--dpi N` | Render resolution (default 200; raise for small print) |
| `--workers N` | Parallel pages (default 2; whole pages are large) |
| `--dry-run` | Show the plan, call nothing |

This command has no text-only fallback: without a model there is nothing to do, so it exits with an explanation rather than writing an empty file.

### `index` — page map

```bash
pdftomd index book.md
pdftomd index ~/Documents/books --reindex
```

`convert` writes a `PAGE n` marker before each page's text. This reads them and writes `book.pages`: one tab-separated row per page giving line numbers and byte offsets. `extract` uses it to chunk on real pages instead of guessing by line count. Optional — everything works without it.

### `extract` — the substance, not the words

```bash
pdftomd extract book.md --dry-run          # see the chunking before spending tokens
pdftomd extract book.md --workers 4
pdftomd extract book.md --resume           # after an interruption
pdftomd extract paper.md --prompt my-prompt.md
```

Splits the Markdown into chunks that fit your model's context window, sends each through an extraction prompt, and writes `book-extraction.md` beside the input. What comes back is the content — claims, definitions, numbers, formulas, conditions, caveats — with the padding gone.

Progress is saved after every chunk, so `--resume` picks up where it stopped.

| Option | Meaning |
|---|---|
| `-o, --output-dir DIR` | Where the extraction goes |
| `--prompt FILE` | Use your own extraction prompt |
| `--chunk-pages N` / `--chunk-lines N` | Chunk size (default 15 pages, else 2000 lines) |
| `--context-window N` | Your model's context size (default 32768) |
| `--max-tokens N` | Max output per chunk (default 16384) |
| `--workers N` | Parallel chunks (default 1) |
| `--resume` | Skip chunks already finished |
| `--strip-images` | Drop image blocks first — saves a lot of tokens |
| `--dry-run` | Show the chunk plan, call nothing |

The built-in prompt is written to suit any subject. See `src/pdftomd/prompts/extract.md` — it is plain Markdown, meant to be edited.

### `batch` — folders

```bash
pdftomd batch convert ~/Documents/books
pdftomd batch convert ~/Documents/books --dry-run
pdftomd batch convert ~/Documents/books --no-llm --workers 6

pdftomd batch extract ~/Documents/books
pdftomd batch extract ~/Documents/books --all
pdftomd batch extract ~/Documents/books --token-limit 80000
```

Both skip work already done, so they are safe to re-run: `convert` ignores a document that already has a `.md`, `extract` ignores a document that already has an `-extraction.md`.

Documents are processed one at a time with several model workers inside each, which keeps the GPU fed without piling requests from several documents on top of each other.

`batch extract` skips small files by default — a two-page note is not worth a chunk pass. `--all` overrides that.

### `sanitize` — tidy filenames

```bash
pdftomd sanitize ~/Downloads/papers           # show what would change
pdftomd sanitize ~/Downloads/papers --apply   # do it
```

Filenames off the web carry spaces, brackets, curly quotes and em dashes. Those break shell commands and Markdown links. This replaces them with underscores.

It is a dry run unless you pass `--apply`, it refuses any rename that would overwrite an existing file, and by default it leaves the `_assets` folders alone — those images are referenced by name from your Markdown.

## Using it from Python

```python
from pathlib import Path

from pdftomd import convert, llm

endpoint = llm.configure(api_base="http://127.0.0.1:1234")
convert.convert_pdf(
    input_path=Path("report.pdf"),
    output_path=Path("report.md"),
    assets_dir=Path("report_assets"),
    endpoint=endpoint,        # or None for text-only
    workers=4,
)
```

`endpoint=None` gives you the pure-Python path with no model at all.

## What you get

```
document.pdf                 input
document.md                  Markdown: YAML front matter, a title, PAGE markers
document_assets/             images named document_p<page>_img<n>.png
  document_p1_img1.png
document.pages               page map, if you ran `index`
document-extraction.md       condensed content, if you ran `extract`
```

The front matter records what happened, so a converted file explains itself:

```yaml
---
source_file: "document.pdf"
format: pdf
title: "Document"
pages: 240
images_described: 87
images_skipped: 31
pages_transcribed: 0
converted: "2025-01-14T09:31:02"
---
```

Keep `document.md` and `document_assets/` together — the image links are relative.

Generated names are made link-safe. A document called `annual report (final).pdf` keeps its Markdown name, but its images land in `annual_report_final_assets/` with matching filenames: a raw space inside a Markdown link destination breaks strict parsers, and brackets annoy every shell.

## Troubleshooting

**`ModuleNotFoundError: No module named 'pymupdf'`** — the venv is not active, or you installed somewhere else. `source .venv/bin/activate && pip install .`

**"no model at … — extracting without image descriptions"** — the server is not running, or is on another port. Check `curl http://127.0.0.1:1234/v1/models`. Conversion still succeeded; only the descriptions are missing.

**A 401 or "check --api-key"** — the server wants authentication. Pass `--api-key` or set `PDFTOMD_API_KEY`.

**"the model name may be wrong"** — you named a model the server does not have. Run without `--model` and let it ask.

**Images come out as black squares** — an unusual colourspace the converter could not map. Confirm with `--no-llm` that the text is fine, then open an issue with the PDF producer name if you can find it.

**Descriptions are poor** — a small model, or one without vision. Check that `/v1/models` lists a multimodal model, and that you loaded it rather than just downloaded it.

**Conversion is slow** — every image is a separate model call. Raise `--workers` if the GPU has room, or use `--no-llm`.

**`ebook-convert` not found** — MOBI needs Calibre. Convert the file to EPUB yourself if you would rather not install it.

## What this does not do

Worth knowing before you point it at something important:

- **No layout reconstruction.** PDF text is flattened in reading order, which is wrong for multi-column pages and for tables in PDFs. Tables in EPUBs survive; tables in PDFs generally do not.
- **Image descriptions are as good as your model.** A 7B vision model is fine for charts and diagrams and unreliable for dense screenshots of text.
- **`transcribe` is slow.** One call per page, and long documents will take a long while. It is a fallback, not the normal route.
- **EPUB image matching is by filename.** Unusual EPUBs may leave an image reference un-upgraded, in which case you get the original link rather than a description.
- **No OCR for text-layer garbage.** If a PDF has a broken text layer, `convert` will copy its garbage faithfully. Use `transcribe`.

## Development

```bash
pip install -e ".[dev,epub]"
python -m pytest
```

The test suite includes a fake OpenAI-compatible server, so the model paths — image description, page transcription, chunk extraction — are tested for real with no GPU and no network.

## License

MIT — see [LICENSE](LICENSE). Use it, change it, ship it.
